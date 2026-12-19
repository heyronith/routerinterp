"""Serialize and validate routing sites from InstrumentationRecord."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from routerinterp.representations.t012.spec import (
    LOOP_TIMES,
    N_EXPERTS_HUGINN,
    N_ROUTING_SITES,
    ROUTING_WINDOW_LAYERS,
    TOP_K,
)
from routerinterp.runtime.huginn import RoutingIndex
from routerinterp.runtime.moe import RoutingTrace


def expected_routing_keys(
    *,
    loop_times: int = LOOP_TIMES,
    layers: tuple[int, ...] = ROUTING_WINDOW_LAYERS,
) -> list[RoutingIndex]:
    keys: list[RoutingIndex] = []
    for iteration in range(loop_times):
        for layer in layers:
            keys.append(("recurrent", int(iteration), int(layer)))
    return keys


def serialize_routing_trace(
    trace: RoutingTrace,
    *,
    n_experts: int = N_EXPERTS_HUGINN,
    top_k: int = TOP_K,
) -> dict[str, Any]:
    logits = trace.router_logits.detach().float().cpu().numpy()
    indices = trace.indices.detach().cpu().numpy().astype(np.int64)
    weights = trace.scores.detach().float().cpu().numpy()
    tpe = trace.tokens_per_expert.detach().cpu().numpy().astype(np.int64)
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("router_logits must be B=1×L×N")
    n_tokens = int(logits.shape[1])
    if int(logits.shape[2]) != int(n_experts):
        raise ValueError(
            f"router_logits n_experts {logits.shape[2]} != pin {n_experts}"
        )
    if indices.shape != (1, n_tokens, top_k):
        raise ValueError(f"expert_indices shape {indices.shape}")
    if weights.shape != (1, n_tokens, top_k):
        raise ValueError(f"routing_weights shape {weights.shape}")
    if tpe.shape != (n_experts,):
        raise ValueError(f"tokens_per_expert shape {tpe.shape}")
    if not np.isfinite(logits).all() or not np.isfinite(weights).all():
        raise ValueError("non-finite routing tensors")
    # Match runtime MoE BF16-compatible renormalization gate (atol/rtol=1e-3).
    row_sums = weights.sum(axis=-1)
    if not np.allclose(row_sums, 1.0, atol=1e-3, rtol=1e-3):
        raise ValueError(
            "routing_weights not BF16-compatible renormalized "
            f"(max |sum-1|={float(np.max(np.abs(row_sums - 1.0)))})"
        )
    # Also verify BF16 round-trip nonnegativity / finiteness.
    # already float from .float(); scores are BF16-sourced
    bf = weights.astype(np.float32)
    if not np.isfinite(bf).all() or np.any(bf < -1e-6):
        raise ValueError("routing_weights not BF16-compatible after float cast")
    expected_tpe = np.bincount(indices.reshape(-1), minlength=n_experts)
    if not np.array_equal(expected_tpe, tpe):
        raise ValueError("tokens_per_expert inconsistent with indices")
    return {
        "router_logits": logits.astype(np.float32),
        "expert_indices": indices,
        "routing_weights": weights.astype(np.float32),
        "tokens_per_expert": tpe,
        "n_tokens": n_tokens,
        "n_experts": int(n_experts),
        "top_k": int(top_k),
        "weight_row_sum_max_abs_err": float(np.max(np.abs(row_sums - 1.0))),
        "dtype_policy": "logits_fp32_weights_from_bf16_compatible_scores",
    }


def extract_primary_window_sites(
    routing: dict[RoutingIndex, RoutingTrace],
    *,
    n_experts: int = N_EXPERTS_HUGINN,
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Capture all 24 required recurrent window sites."""
    expected = expected_routing_keys()
    sites: dict[str, Any] = {}
    missing: list[str] = []
    for key in expected:
        stage, iteration, layer = key
        if key not in routing:
            missing.append(f"{stage}:{iteration}:{layer}")
            continue
        payload = serialize_routing_trace(
            routing[key], n_experts=n_experts, top_k=top_k
        )
        site_id = f"iter{iteration}_layer{layer}"
        sites[site_id] = {
            "stage": stage,
            "iteration": int(iteration),
            "layer": int(layer),
            **payload,
        }
    if missing:
        raise ValueError(f"missing routing sites ({len(missing)}): {missing[:5]}")
    if len(sites) != N_ROUTING_SITES:
        raise ValueError(f"expected {N_ROUTING_SITES} sites, got {len(sites)}")
    return {
        "ok": True,
        "n_sites": len(sites),
        "n_experts": int(n_experts),
        "top_k": int(top_k),
        "layers": list(ROUTING_WINDOW_LAYERS),
        "loop_times": LOOP_TIMES,
        "sites": sites,
    }


def activations_from_end_of_core_states(
    end_of_core_states: dict[int, torch.Tensor],
    *,
    last_token_index: int,
    model_dim: int,
) -> np.ndarray:
    """Stack last-token end-of-core vectors into (loop_times, model_dim)."""
    rows: list[np.ndarray] = []
    for it in range(LOOP_TIMES):
        if it not in end_of_core_states:
            raise ValueError(f"missing end_of_core iteration {it}")
        state = end_of_core_states[it]
        if state.ndim != 3 or state.shape[0] != 1:
            raise ValueError("end_of_core state must be B=1×L×D")
        vec = state[0, last_token_index].detach().float().cpu().numpy()
        if vec.shape != (model_dim,):
            raise ValueError(f"activation dim {vec.shape} != {model_dim}")
        rows.append(vec.astype(np.float64))
    return np.stack(rows, axis=0)


def verify_checkpoint_routing_semantics(
    *,
    n_experts_observed: int,
    top_k_observed: int,
    n_experts_pin: int = N_EXPERTS_HUGINN,
    top_k_pin: int = TOP_K,
) -> dict[str, Any]:
    if n_experts_observed != n_experts_pin:
        raise ValueError(
            f"n_experts observed {n_experts_observed} != pin {n_experts_pin}"
        )
    if top_k_observed != top_k_pin:
        raise ValueError(f"top_k observed {top_k_observed} != pin {top_k_pin}")
    return {
        "ok": True,
        "n_experts": n_experts_pin,
        "top_k": top_k_pin,
        "routing_semantics": "sigmoid_topk_renormalized_weights",
    }
