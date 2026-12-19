"""Verify router-logit / expert / weight / token / layer / iteration alignment."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t012.spec import (
    LOOP_TIMES,
    N_EXPERTS_HUGINN,
    ROUTING_WINDOW_LAYERS,
    TOP_K,
)


def synthesize_aligned_routing_bundle(
    *,
    n_tokens: int = 16,
    n_experts: int = N_EXPERTS_HUGINN,
    top_k: int = TOP_K,
    layers: tuple[int, ...] = ROUTING_WINDOW_LAYERS,
    loop_times: int = LOOP_TIMES,
    seed: int = 0,
) -> dict[str, Any]:
    """Synthetic RoutingTrace-shaped bundle with consistent axes (CPU fixture)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    sites: dict[str, dict[str, Any]] = {}
    for iteration in range(loop_times):
        for layer in layers:
            logits = rng.normal(size=(1, n_tokens, n_experts)).astype(np.float64)
            # top-k by logit
            idx = np.argpartition(-logits, top_k, axis=-1)[..., :top_k]
            raw = np.take_along_axis(logits, idx, axis=-1)
            # sigmoid-style positive scores then renormalize across k
            scores = 1.0 / (1.0 + np.exp(-raw))
            scores = scores / scores.sum(axis=-1, keepdims=True)
            tokens_per_expert = np.bincount(
                idx.reshape(-1), minlength=n_experts
            ).astype(np.int64)
            key = f"iter{iteration}_layer{layer}"
            sites[key] = {
                "iteration": iteration,
                "layer": layer,
                "router_logits": logits,
                "expert_indices": idx.astype(np.int64),
                "routing_weights": scores,
                "tokens_per_expert": tokens_per_expert,
                "n_tokens": n_tokens,
                "n_experts": n_experts,
                "top_k": top_k,
            }
    return {
        "sites": sites,
        "n_tokens": n_tokens,
        "n_experts": n_experts,
        "top_k": top_k,
        "layers": list(layers),
        "loop_times": loop_times,
    }


def verify_routing_alignment(bundle: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed alignment checks across routing fields and index axes."""
    sites = bundle["sites"]
    n_tokens = int(bundle["n_tokens"])
    n_experts = int(bundle["n_experts"])
    top_k = int(bundle["top_k"])
    errors: list[str] = []
    checked = 0
    for key, site in sites.items():
        checked += 1
        logits = np.asarray(site["router_logits"])
        indices = np.asarray(site["expert_indices"])
        weights = np.asarray(site["routing_weights"])
        tpe = np.asarray(site["tokens_per_expert"])
        if logits.ndim != 3 or logits.shape[0] != 1:
            errors.append(f"{key}: router_logits must be B=1×L×N")
        if logits.shape[1] != n_tokens or logits.shape[2] != n_experts:
            errors.append(f"{key}: router_logits shape mismatch")
        if indices.shape != (1, n_tokens, top_k):
            errors.append(f"{key}: expert_indices shape mismatch")
        if weights.shape != (1, n_tokens, top_k):
            errors.append(f"{key}: routing_weights shape mismatch")
        if tpe.shape != (n_experts,):
            errors.append(f"{key}: tokens_per_expert shape mismatch")
        if indices.min() < 0 or indices.max() >= n_experts:
            errors.append(f"{key}: expert_indices out of range")
        if not np.isfinite(logits).all() or not np.isfinite(weights).all():
            errors.append(f"{key}: non-finite logits/weights")
        row_sums = weights.sum(axis=-1)
        if not np.allclose(row_sums, 1.0, atol=1e-5):
            errors.append(f"{key}: routing_weights not renormalized")
        # tokens_per_expert must match flattened indices
        expected = np.bincount(indices.reshape(-1), minlength=n_experts)
        if not np.array_equal(expected, tpe):
            errors.append(f"{key}: tokens_per_expert inconsistent with indices")
        if int(site["iteration"]) < 0 or int(site["iteration"]) >= int(
            bundle["loop_times"]
        ):
            errors.append(f"{key}: iteration out of range")
        if int(site["layer"]) not in set(bundle["layers"]):
            errors.append(f"{key}: layer outside routing window")
    return {
        "ok": len(errors) == 0,
        "n_sites_checked": checked,
        "errors": errors,
        "axes_verified": [
            "token",
            "layer",
            "recurrent_iteration",
            "expert",
            "top_k_slot",
        ],
        "production_expert_count_pin": N_EXPERTS_HUGINN,
        "note": (
            "Synthetic verification uses reduced n_experts for CPU speed; "
            "production extraction must use Huginn n_experts pin."
        ),
    }
