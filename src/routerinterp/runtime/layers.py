"""Transformer MoE block: attention then MoE (unfused)."""

from __future__ import annotations

from torch import Tensor, nn

from routerinterp.runtime.attention import AttentionBackend, CausalAttention
from routerinterp.runtime.moe import NormalizedMoE, RoutingTrace
from routerinterp.runtime.norms import AffineGainMode


class TransformerMoEBlock(nn.Module):
    def __init__(
        self,
        *,
        layer_id: int,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_head_dim: int,
        expert_inter_dim: int,
        num_experts: int,
        num_activated_experts: int,
        rmsnorm_eps: float,
        rmsnorm_affine_gain_mode: AffineGainMode = "kernel_param_dtype",
        attention_backend: AttentionBackend = "eager",
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.attention = CausalAttention(
            model_dim=model_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rope_head_dim=rope_head_dim,
            rmsnorm_eps=rmsnorm_eps,
            attention_backend=attention_backend,
            rmsnorm_affine_gain_mode=rmsnorm_affine_gain_mode,
        )
        self.moe = NormalizedMoE(
            model_dim=model_dim,
            expert_inter_dim=expert_inter_dim,
            num_experts=num_experts,
            num_activated_experts=num_activated_experts,
            rmsnorm_eps=rmsnorm_eps,
            rmsnorm_affine_gain_mode=rmsnorm_affine_gain_mode,
        )

    def forward(
        self,
        x: Tensor,
        freqs_cis: Tensor,
        *,
        return_routing: bool = False,
        fixed_indices: Tensor | None = None,
        fixed_scores: Tensor | None = None,
        logit_bias: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, RoutingTrace]:
        y = self.attention(x, freqs_cis)
        need_trace = (
            return_routing
            or fixed_indices is not None
            or fixed_scores is not None
            or logit_bias is not None
        )
        if need_trace:
            out, trace = self.moe(
                y,
                return_trace=True,
                fixed_indices=fixed_indices,
                fixed_scores=fixed_scores,
                logit_bias=logit_bias,
            )
            if return_routing:
                return out, trace
            return out
        return self.moe(y)
