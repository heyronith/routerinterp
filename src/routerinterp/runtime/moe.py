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


def topk_sigmoid_route(
    x: Tensor,
    weight: Tensor,
    *,
    n_experts: int,
    topk: int,
    fixed_indices: Tensor | None = None,
) -> RoutingTrace:
    """Match xLLM TopKRouting forward (TP=1, no bias, no scaling).

    When ``fixed_indices`` is provided (Appendix C frozen-identity path), reuse
    those expert identities and **recompute + renormalize** sigmoid scores from
    the *current* hidden state — do not reuse frozen scores.
    """
    logits = F.linear(x, weight).to(torch.float32)
    scores = torch.sigmoid(logits)
    if fixed_indices is None:
        indices = torch.topk(scores, topk, dim=-1).indices
    else:
        if fixed_indices.shape != (*x.shape[:-1], topk):
            raise ValueError(
                "fixed_indices must have shape "
                f"{(*x.shape[:-1], topk)}, got {tuple(fixed_indices.shape)}"
            )
        indices = fixed_indices.to(device=x.device, dtype=torch.long)
    gathered = torch.gather(scores, dim=-1, index=indices)
    if topk > 1:
        gathered = gathered / gathered.sum(dim=-1, keepdim=True)
    gathered = gathered.to(dtype=x.dtype)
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
