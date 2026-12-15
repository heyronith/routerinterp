"""Routing clamp / replay overrides with fail-closed validation (T007-R1)."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import Tensor

from routerinterp.runtime.huginn import RoutingIndex
from routerinterp.runtime.moe import RoutingTrace

ClampMode = Literal["indices_and_weights", "indices_only"]


class RoutingOverrideError(ValueError):
    """Fail-closed routing override rejection."""


def recompute_tokens_per_expert(indices: Tensor, n_experts: int) -> Tensor:
    """Recompute dispatch counts from active expert identities."""
    return torch.bincount(indices.reshape(-1), minlength=n_experts)


def validate_routing_override_tensors(
    *,
    indices: Tensor,
    scores: Tensor | None,
    n_experts: int,
    topk: int,
    mode: ClampMode,
    context: str = "routing_override",
) -> None:
    """Fail-closed checks for override identities and weights."""
    if indices.dtype not in (torch.int64, torch.int32, torch.long):
        raise RoutingOverrideError(
            f"{context}: indices dtype must be integer, got {indices.dtype}"
        )
    if indices.ndim < 1 or indices.shape[-1] != topk:
        raise RoutingOverrideError(
            f"{context}: indices last dim must be topk={topk}, "
            f"got {tuple(indices.shape)}"
        )
    if indices.numel() == 0:
        raise RoutingOverrideError(f"{context}: empty override indices")
    idx_min = int(indices.min().item())
    idx_max = int(indices.max().item())
    if idx_min < 0 or idx_max >= n_experts:
        raise RoutingOverrideError(
            f"{context}: indices out of range for n_experts={n_experts} "
            f"(min={idx_min}, max={idx_max})"
        )
    # Unique expert identities per token position (no duplicate top-k slots).
    flat = indices.reshape(-1, topk)
    for row in flat:
        if int(torch.unique(row).numel()) != topk:
            raise RoutingOverrideError(
                f"{context}: expert identities must be unique per token "
                f"(topk={topk}); got {row.tolist()}"
            )

    if mode == "indices_only":
        if scores is not None:
            raise RoutingOverrideError(
                f"{context}: indices_only mode must not supply fixed_scores"
            )
        return

    if scores is None:
        raise RoutingOverrideError(
            f"{context}: indices_and_weights mode requires fixed_scores"
        )
    if scores.shape != indices.shape:
        raise RoutingOverrideError(
            f"{context}: scores shape {tuple(scores.shape)} != "
            f"indices shape {tuple(indices.shape)}"
        )
    scores_f = scores.float()
    if not torch.isfinite(scores_f).all():
        raise RoutingOverrideError(f"{context}: scores must be finite")
    if bool((scores_f < 0).any().item()):
        raise RoutingOverrideError(f"{context}: scores must be nonnegative")
    # BF16-compatible normalization: renormalized top-k weights sum to 1.
    if topk > 1:
        row_sums = scores_f.reshape(-1, topk).sum(dim=-1)
        ones = torch.ones_like(row_sums)
        if not torch.allclose(row_sums, ones, atol=1e-3, rtol=1e-3):
            raise RoutingOverrideError(
                f"{context}: normalized weights must sum to 1 along topk "
                f"(max |sum-1|={float((row_sums - 1).abs().max().item())})"
            )
    # Round-trip through bf16 must remain finite / nonnegative.
    bf = scores_f.to(torch.bfloat16).float()
    if not torch.isfinite(bf).all() or bool((bf < 0).any().item()):
        raise RoutingOverrideError(
            f"{context}: scores are not BF16-compatible after cast"
        )


def validate_routing_override(
    trace: RoutingTrace,
    *,
    n_experts: int,
    topk: int,
    mode: ClampMode = "indices_and_weights",
    context: str = "routing_override",
) -> None:
    validate_routing_override_tensors(
        indices=trace.indices,
        scores=trace.scores if mode == "indices_and_weights" else None,
        n_experts=n_experts,
        topk=topk,
        mode=mode,
        context=context,
    )


def expected_override_keys(
    *,
    iteration: int,
    layer_ids: list[int],
) -> list[RoutingIndex]:
    if not layer_ids:
        raise RoutingOverrideError("layer_ids must be a non-empty explicit list")
    return [("recurrent", int(iteration), int(lid)) for lid in layer_ids]


def override_dicts_for_iteration(
    source: dict[RoutingIndex, RoutingTrace],
    *,
    iteration: int,
    mode: ClampMode,
    layer_ids: list[int],
    n_experts: int,
    topk: int,
) -> tuple[dict[int, Tensor], dict[int, Tensor] | None]:
    """Build per-layer overrides with complete source coverage (fail-closed).

    ``layer_ids`` is required. Every ``(recurrent, iteration, layer)`` key must
    exist in ``source``. ``tokens_per_expert`` is recomputed on the MoE path.
    """
    if not layer_ids:
        raise RoutingOverrideError(
            "override requires explicit non-empty layer_ids (fail-closed)"
        )
    missing: list[RoutingIndex] = []
    fixed_idx: dict[int, Tensor] = {}
    fixed_scores: dict[int, Tensor] = {}
    for lid in layer_ids:
        key: RoutingIndex = ("recurrent", int(iteration), int(lid))
        if key not in source:
            missing.append(key)
            continue
        tr = source[key]
        validate_routing_override(
            tr,
            n_experts=n_experts,
            topk=topk,
            mode=mode,
            context=f"override{key}",
        )
        fixed_idx[int(lid)] = tr.indices
        if mode == "indices_and_weights":
            fixed_scores[int(lid)] = tr.scores
    if missing:
        raise RoutingOverrideError(
            f"incomplete source coverage for iteration={iteration}: "
            f"missing keys {missing}"
        )
    if mode == "indices_only":
        return fixed_idx, None
    return fixed_idx, fixed_scores


def verify_targeted_route_reproduction(
    *,
    observed: dict[RoutingIndex, RoutingTrace],
    source: dict[RoutingIndex, RoutingTrace],
    targeted_keys: list[RoutingIndex],
    mode: ClampMode,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Require observed routes to equal source routes at every targeted site."""
    mismatches: list[dict[str, Any]] = []
    for key in targeted_keys:
        if key not in observed:
            mismatches.append({"key": key, "reason": "missing_in_observed"})
            continue
        if key not in source:
            mismatches.append({"key": key, "reason": "missing_in_source"})
            continue
        o = observed[key]
        s = source[key]
        if not torch.equal(o.indices, s.indices):
            mismatches.append({"key": key, "reason": "indices_mismatch"})
            continue
        if mode == "indices_and_weights":
            if atol <= 0:
                ok_scores = torch.equal(o.scores, s.scores)
            else:
                ok_scores = bool(
                    torch.allclose(o.scores.float(), s.scores.float(), atol=atol)
                )
            if not ok_scores:
                mismatches.append({"key": key, "reason": "scores_mismatch"})
    return {
        "ok": len(mismatches) == 0,
        "n_targeted": len(targeted_keys),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:20],
        "mode": mode,
    }


def verify_untargeted_sites_free(
    *,
    overrides_applied_sites: set[tuple[int, int]],
    targeted_sites: set[tuple[int, int]],
    free_sites: list[tuple[int, int]],
) -> dict[str, Any]:
    """Confirm overrides were applied only at targeted (iteration, layer) sites."""
    illegal = sorted(overrides_applied_sites - targeted_sites)
    leaked = [
        (it, lid)
        for it, lid in free_sites
        if (int(it), int(lid)) in overrides_applied_sites
    ]
    return {
        "ok": len(illegal) == 0 and len(leaked) == 0,
        "illegal_override_sites": illegal[:20],
        "leaked_free_sites": leaked[:20],
        "n_free_sites_checked": len(free_sites),
        "n_overrides_applied": len(overrides_applied_sites),
    }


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
