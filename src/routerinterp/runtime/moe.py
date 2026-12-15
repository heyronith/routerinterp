"""Sigmoid top-2 MoE + sequential SwiGLU experts (TP=1)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from routerinterp.runtime.norms import AffineGainMode, GroupRMSNorm


@dataclass
class RoutingTrace:
    scores: Tensor  # B L K (renormalized)
    indices: Tensor  # B L K
    tokens_per_expert: Tensor  # N
    router_logits: Tensor  # B L N (fp32)


def _validate_override_payload(
    *,
    fixed_indices: Tensor,
    fixed_scores: Tensor | None,
    n_experts: int,
    topk: int,
    expected_prefix: tuple[int, ...],
) -> None:
    """Fail-closed checks shared with instrumentation overrides."""
    if fixed_indices.dtype not in (torch.int64, torch.int32, torch.long):
        raise ValueError(
            f"fixed_indices dtype must be integer, got {fixed_indices.dtype}"
        )
    expected = (*expected_prefix, topk)
    if tuple(fixed_indices.shape) != expected:
        raise ValueError(
            f"fixed_indices must have shape {expected}, "
            f"got {tuple(fixed_indices.shape)}"
        )
    if fixed_indices.numel() == 0:
        raise ValueError("fixed_indices must be non-empty")
    idx_min = int(fixed_indices.min().item())
    idx_max = int(fixed_indices.max().item())
    if idx_min < 0 or idx_max >= n_experts:
        raise ValueError(
            f"fixed_indices out of range for n_experts={n_experts} "
            f"(min={idx_min}, max={idx_max})"
        )
    flat = fixed_indices.reshape(-1, topk)
    for row in flat:
        if int(torch.unique(row).numel()) != topk:
            raise ValueError(
                f"fixed_indices must be unique per token (topk={topk}); "
                f"got {row.tolist()}"
            )
    if fixed_scores is None:
        return
    if tuple(fixed_scores.shape) != tuple(fixed_indices.shape):
        raise ValueError(
            "fixed_scores must match fixed_indices shape "
            f"{tuple(fixed_indices.shape)}, got {tuple(fixed_scores.shape)}"
        )
    scores_f = fixed_scores.float()
    if not torch.isfinite(scores_f).all():
        raise ValueError("fixed_scores must be finite")
    if bool((scores_f < 0).any().item()):
        raise ValueError("fixed_scores must be nonnegative")
    if topk > 1:
        row_sums = scores_f.reshape(-1, topk).sum(dim=-1)
        ones = torch.ones_like(row_sums)
        if not torch.allclose(row_sums, ones, atol=1e-3, rtol=1e-3):
            raise ValueError(
                "fixed_scores must be BF16-compatible normalized weights "
                f"(max |sum-1|={float((row_sums - 1).abs().max().item())})"
            )
    bf = scores_f.to(torch.bfloat16).float()
    if not torch.isfinite(bf).all() or bool((bf < 0).any().item()):
        raise ValueError("fixed_scores are not BF16-compatible after cast")


def topk_sigmoid_route(
    x: Tensor,
    weight: Tensor,
    *,
    n_experts: int,
    topk: int,
    fixed_indices: Tensor | None = None,
    fixed_scores: Tensor | None = None,
    logit_bias: Tensor | None = None,
) -> RoutingTrace:
    """Match xLLM TopKRouting forward (TP=1, no bias, no scaling).

    Override modes (T007 / ITR-01-F7 / T007-R1):

    - ``fixed_indices`` only (secondary / Appendix C): reuse identities;
      **recompute + renormalize** sigmoid scores from the *current* hidden state.
    - ``fixed_indices`` + ``fixed_scores`` (primary clamp): reuse identities and
      the provided (already normalized) weights. ``tokens_per_expert`` is always
      recomputed from the active indices after any override.

    ``logit_bias`` (optional) adds a vector/tensor to router logits before
    sigmoid (engineering positive control). Overrides remain fail-closed.
    """
    logits = F.linear(x, weight).to(torch.float32)
    if logit_bias is not None:
        bias = logit_bias.to(device=logits.device, dtype=logits.dtype)
        if bias.ndim == 1:
            if bias.shape[0] != n_experts:
                raise ValueError(
                    f"logit_bias length {bias.shape[0]} != n_experts={n_experts}"
                )
            logits = logits + bias.view(1, 1, n_experts)
        elif bias.shape == logits.shape:
            logits = logits + bias
        elif bias.shape == (n_experts,):
            logits = logits + bias.view(1, 1, n_experts)
        else:
            raise ValueError(
                f"logit_bias shape {tuple(bias.shape)} incompatible with "
                f"logits {tuple(logits.shape)}"
            )
        if not torch.isfinite(logits).all():
            raise ValueError("router logits not finite after logit_bias")
    scores = torch.sigmoid(logits)
    if fixed_indices is None:
        if fixed_scores is not None:
            raise ValueError("fixed_scores requires fixed_indices")
        indices = torch.topk(scores, topk, dim=-1).indices
        gathered = torch.gather(scores, dim=-1, index=indices)
        if topk > 1:
            gathered = gathered / gathered.sum(dim=-1, keepdim=True)
        gathered = gathered.to(dtype=x.dtype)
    else:
        _validate_override_payload(
            fixed_indices=fixed_indices,
            fixed_scores=fixed_scores,
            n_experts=n_experts,
            topk=topk,
            expected_prefix=tuple(x.shape[:-1]),
        )
        indices = fixed_indices.to(device=x.device, dtype=torch.long)
        if fixed_scores is None:
            gathered = torch.gather(scores, dim=-1, index=indices)
            if topk > 1:
                denom = gathered.sum(dim=-1, keepdim=True)
                if not torch.isfinite(denom).all() or bool((denom <= 0).any().item()):
                    raise ValueError("invalid gathered score mass under override")
                gathered = gathered / denom
            gathered = gathered.to(dtype=x.dtype)
        else:
            gathered = fixed_scores.to(device=x.device, dtype=x.dtype)
    if not torch.isfinite(gathered.float()).all():
        raise ValueError("routing scores not finite after override/normalization")
    # Always recompute dispatch counts from the active identities.
    tokens_per_expert = torch.bincount(indices.reshape(-1), minlength=n_experts)
    return RoutingTrace(
        scores=gathered,
        indices=indices,
        tokens_per_expert=tokens_per_expert,
        router_logits=logits,
    )


class ExpertSwiGLU(nn.Module):
    """Packed experts: weight1/2/3 with shapes matching xLLM Expert at TP=1."""

    def __init__(
        self,
        model_dim: int,
        expert_inter_dim: int,
        num_experts: int,
    ) -> None:
        super().__init__()
        self.model_dim = model_dim
        self.inter_dim = expert_inter_dim
        self.n_experts = num_experts
        self.weight1 = nn.Parameter(
            torch.empty(num_experts * expert_inter_dim, model_dim)
        )
        self.weight2 = nn.Parameter(
            torch.empty(num_experts * model_dim, expert_inter_dim)
        )
        self.weight3 = nn.Parameter(
            torch.empty(num_experts * expert_inter_dim, model_dim)
        )
        nn.init.normal_(self.weight1, std=0.02)
        nn.init.normal_(self.weight2, std=0.02)
        nn.init.normal_(self.weight3, std=0.02)

    def forward(self, x: Tensor, group_sizes: list[int]) -> Tensor:
        # x: (sum group_sizes) × D in expert-sorted order
        w1 = self.weight1.view(self.n_experts, self.inter_dim, self.model_dim)
        w2 = self.weight2.view(self.n_experts, self.model_dim, self.inter_dim)
        w3 = self.weight3.view(self.n_experts, self.inter_dim, self.model_dim)
        outs: list[Tensor] = []
        offset = 0
        for expert_id, size in enumerate(group_sizes):
            if size == 0:
                continue
            chunk = x[offset : offset + size]
            offset += size
            h1 = F.silu(F.linear(chunk, w1[expert_id]))
            h3 = F.linear(chunk, w3[expert_id])
            outs.append(F.linear(h1 * h3, w2[expert_id]))
        if not outs:
            return x
        return torch.cat(outs, dim=0)


class NormalizedMoE(nn.Module):
    def __init__(
        self,
        *,
        model_dim: int,
        expert_inter_dim: int,
        num_experts: int,
        num_activated_experts: int,
        rmsnorm_eps: float,
        rmsnorm_affine_gain_mode: AffineGainMode = "kernel_param_dtype",
    ) -> None:
        super().__init__()
        self.n_experts = num_experts
        self.topk = num_activated_experts
        self.norm = GroupRMSNorm(
            model_dim,
            eps=rmsnorm_eps,
            affine_gain_mode=rmsnorm_affine_gain_mode,
        )
        self.router = nn.Linear(model_dim, num_experts, bias=False)
        self.experts = ExpertSwiGLU(model_dim, expert_inter_dim, num_experts)

    def forward(
        self,
        x: Tensor,
        *,
        return_trace: bool = False,
        fixed_indices: Tensor | None = None,
        fixed_scores: Tensor | None = None,
        logit_bias: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, RoutingTrace]:
        residual = x
        x = self.norm(x)
        bsz, slen, dim = x.shape
        trace = topk_sigmoid_route(
            x,
            self.router.weight,
            n_experts=self.n_experts,
            topk=self.topk,
            fixed_indices=fixed_indices,
            fixed_scores=fixed_scores,
            logit_bias=logit_bias,
        )
        flat = x.reshape(bsz * slen, dim)
        indices_flat = trace.indices.reshape(-1)
        sorted_indices = torch.argsort(indices_flat, stable=True)
        permute_indices = sorted_indices // self.topk
        group_sizes = trace.tokens_per_expert.tolist()
        permuted = flat.index_select(0, permute_indices)
        y = self.experts(permuted, group_sizes)
        # Inverse permute + score-weighted reduce (torch backend).
        inverse = torch.argsort(sorted_indices, stable=True)
        y = y.index_select(0, inverse)
        y = (y.view(bsz, slen, self.topk, dim) * trace.scores.unsqueeze(-1)).sum(dim=2)
        out = y + residual
        if return_trace:
            return out, trace
        return out
