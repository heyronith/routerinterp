"""Huginn-500B runtime configuration (TP=1, unfused)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HuginnRuntimeConfig:
    vocab_size: int = 250624
    model_dim: int = 1536
    num_layers: int = 28
    huginn_prelude_layers: int = 8
    huginn_recurrent_layers: int = 12
    huginn_coda_layers: int = 8
    loop_times: int = 8
    num_heads: int = 24
    num_kv_heads: int = 6
    head_dim: int = 64
    rope_head_dim: int = 64
    rope_base: float = 1_000_000.0
    max_positions: int = 8192
    num_experts: int = 25
    num_activated_experts: int = 2
    expert_inter_dim: int = 2432
    rmsnorm_eps: float = 1e-6
    apply_rmsnorm_affine: bool = True

    @property
    def loop_start_layer(self) -> int:
        return self.huginn_prelude_layers

    @property
    def loop_end_layer(self) -> int:
        return self.huginn_prelude_layers + self.huginn_recurrent_layers

    def validate(self) -> None:
        if (
            self.huginn_prelude_layers
            + self.huginn_recurrent_layers
            + self.huginn_coda_layers
            != self.num_layers
        ):
            raise ValueError("layer counts must sum to num_layers")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.head_dim * self.num_heads != self.model_dim:
            raise ValueError("head_dim * num_heads must equal model_dim")


def tiny_fixture_config(
    *,
    vocab_size: int = 128,
    model_dim: int = 64,
    num_layers: int = 7,
    prelude: int = 2,
    recurrent: int = 3,
    coda: int = 2,
    loop_times: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_experts: int = 4,
    expert_inter_dim: int = 32,
) -> HuginnRuntimeConfig:
    """Small random-weight config for local unit tests (not pretrained fidelity)."""
    head_dim = model_dim // num_heads
    return HuginnRuntimeConfig(
        vocab_size=vocab_size,
        model_dim=model_dim,
        num_layers=num_layers,
        huginn_prelude_layers=prelude,
        huginn_recurrent_layers=recurrent,
        huginn_coda_layers=coda,
        loop_times=loop_times,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_head_dim=head_dim,
        rope_base=10_000.0,
        max_positions=512,
        num_experts=num_experts,
        num_activated_experts=2,
        expert_inter_dim=expert_inter_dim,
    )
