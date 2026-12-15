"""Routing clamp / replay overrides with tokens_per_expert recompute (T007)."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import Tensor

from routerinterp.runtime.huginn import RoutingIndex
from routerinterp.runtime.moe import RoutingTrace

ClampMode = Literal["indices_and_weights", "indices_only"]


def recompute_tokens_per_expert(indices: Tensor, n_experts: int) -> Tensor:
    """Recompute dispatch counts from active expert identities."""
    return torch.bincount(indices.reshape(-1), minlength=n_experts)


def validate_routing_override(
    trace: RoutingTrace,
    *,
    n_experts: int,
    topk: int,
) -> None:
    if trace.indices.ndim < 1 or trace.indices.shape[-1] != topk:
        raise ValueError(
            f"override indices last dim must be topk={topk}, got {trace.indices.shape}"
        )
    if trace.scores.shape != trace.indices.shape:
        raise ValueError("override scores must match indices shape")
    idx_min = int(trace.indices.min().item())
    idx_max = int(trace.indices.max().item())
    if idx_min < 0 or idx_max >= n_experts:
        raise ValueError(
            f"override indices out of range for n_experts={n_experts}"
        )


def override_dicts_for_iteration(
    source: dict[RoutingIndex, RoutingTrace],
    *,
    iteration: int,
    mode: ClampMode,
    layer_ids: list[int] | None = None,
) -> tuple[dict[int, Tensor], dict[int, Tensor] | None]:
    """Build per-layer fixed_indices (+ optional fixed_scores) for one iteration.

    ``tokens_per_expert`` is not stored here; the MoE path recomputes it from
    the active indices on every override.
    """
    fixed_idx: dict[int, Tensor] = {}
    fixed_scores: dict[int, Tensor] = {}
    for (stage, it, lid), tr in source.items():
        if stage != "recurrent" or int(it) != int(iteration):
            continue
        if layer_ids is not None and int(lid) not in layer_ids:
            continue
        fixed_idx[int(lid)] = tr.indices
        if mode == "indices_and_weights":
            fixed_scores[int(lid)] = tr.scores
    if not fixed_idx:
        return {}, None
    if mode == "indices_only":
        return fixed_idx, None
    return fixed_idx, fixed_scores


def clamp_coverage(
    *,
    baseline: dict[RoutingIndex, RoutingTrace],
    intervened: dict[RoutingIndex, RoutingTrace],
    clamp_keys: list[RoutingIndex],
) -> dict[str, Any]:
    """Fraction of intervention-induced weight change covered by the clamp window."""
    total_change = 0.0
    covered_change = 0.0
    clamp_set = set(clamp_keys)
    for key, b_tr in baseline.items():
        if key not in intervened:
            continue
        i_tr = intervened[key]
        # Expand to full expert dim via scatter for TV-style mass change.
        n_experts = int(b_tr.router_logits.shape[-1])
        b_full = torch.zeros(
            *b_tr.indices.shape[:-1],
            n_experts,
            dtype=torch.float32,
            device=b_tr.scores.device,
        )
        i_full = torch.zeros_like(b_full)
        b_full.scatter_(-1, b_tr.indices, b_tr.scores.float())
        i_full.scatter_(-1, i_tr.indices, i_tr.scores.float())
        delta = (i_full - b_full).abs().sum().item()
        total_change += delta
        if key in clamp_set:
            covered_change += delta
    coverage = covered_change / total_change if total_change > 0 else 1.0
    return {
        "total_weight_change_l1": total_change,
        "covered_weight_change_l1": covered_change,
        "coverage": coverage,
        "provisional_threshold": 0.80,
        "adequate": coverage >= 0.80 - 1e-12,
        "n_clamp_keys": len(clamp_keys),
    }
