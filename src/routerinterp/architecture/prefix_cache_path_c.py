"""Path-C prefix-cache revalidation (T006).

Exact agreement required for cache adoption in this initial validation.
If unsuccessful, caching remains disabled pending research-lead disposition.
Intervention batching is not enabled.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.cache_boundary import (
    BOUNDARY_COMPLETED_RECURRENCES,
    H1_MEASUREMENT_LAYERS,
    expected_h1_routing_keys,
    expected_h2_routing_keys,
    uncached_h2_reference,
)
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    assert_optimizations_disabled,
    assert_scientific_batch_geometry,
)
from routerinterp.runtime.huginn import HuginnMinimal, hashed_normal_state


def _exact_tensor(a: Tensor, b: Tensor) -> dict[str, Any]:
    if a.shape != b.shape:
        return {
            "exact": False,
            "shape_match": False,
            "max_abs_err": None,
            "a_shape": list(a.shape),
            "b_shape": list(b.shape),
        }
    max_err = float((a.float() - b.float()).abs().max().item())
    return {
        "exact": bool(torch.equal(a, b)),
        "shape_match": True,
        "max_abs_err": max_err,
        "bit_identical": bool(torch.equal(a, b)),
    }


def _compare_routing_exact(
    cont: dict[Any, Any],
    ref: dict[Any, Any],
    expected_keys: list[tuple[str, int, int]],
) -> dict[str, Any]:
    missing_c = [list(k) for k in expected_keys if k not in cont]
    missing_r = [list(k) for k in expected_keys if k not in ref]
    rows: list[dict[str, Any]] = []
    indices_exact = True
    weights_exact = True
    for key in expected_keys:
        if key not in cont or key not in ref:
            indices_exact = False
            weights_exact = False
            rows.append({"key": list(key), "missing": True})
            continue
        c_tr, r_tr = cont[key], ref[key]
        idx_ok = bool(torch.equal(c_tr.indices, r_tr.indices))
        w_ok = bool(torch.equal(c_tr.scores, r_tr.scores))
        indices_exact = indices_exact and idx_ok
        weights_exact = weights_exact and w_ok
        rows.append(
            {
                "key": list(key),
                "indices_exact": idx_ok,
                "normalized_weights_exact": w_ok,
                "scores_max_abs_err": float(
                    (c_tr.scores.float() - r_tr.scores.float()).abs().max().item()
                ),
            }
        )
    return {
        "indices_exact": indices_exact,
        "normalized_weights_exact": weights_exact,
        "missing_in_cached": missing_c,
        "missing_in_reference": missing_r,
        "keys": rows,
        "ok": indices_exact
        and weights_exact
        and not missing_c
        and not missing_r,
    }


@torch.inference_mode()
def uncached_h1_reference(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    completed_recurrences: int,
    h1_measurement_layers: int = H1_MEASUREMENT_LAYERS,
) -> dict[str, Any]:
    """Independent uncached H1 three-layer window after completed recurrences."""
    return model.h1_three_layer_reference(
        tokens,
        h1_measurement_layers=h1_measurement_layers,
        completed_recurrences=completed_recurrences,
        return_routing=True,
        compute_logits=True,
    )


@torch.inference_mode()
def validate_prefix_cache_exact(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    kind: str,
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
    h1_measurement_layers: int = H1_MEASUREMENT_LAYERS,
) -> dict[str, Any]:
    """Cached vs uncached exact agreement under locked Path-C geometry."""
    assert_scientific_batch_geometry(tokens, context=f"t006_cache_{kind}")
    # Cache validation itself is the gate; do not enable optimization globally.
    assert_optimizations_disabled(
        intervention_batching=False,
        prefix_cache=False,
        context="t006_cache_validation_policy_still_disabled",
    )
    if kind == "h1_three_layer":
        ref = uncached_h1_reference(
            model,
            tokens,
            completed_recurrences=completed_recurrences,
            h1_measurement_layers=h1_measurement_layers,
        )
        expected = expected_h1_routing_keys(
            model,
            completed_recurrences=completed_recurrences,
            h1_measurement_layers=h1_measurement_layers,
        )
    elif kind == "h2_full_tail":
        ref = uncached_h2_reference(
            model,
            tokens,
            completed_recurrences=completed_recurrences,
            return_routing=True,
            compute_logits=True,
        )
        expected = expected_h2_routing_keys(
            model, completed_recurrences=completed_recurrences
        )
    else:
        raise ValueError(f"unknown kind: {kind}")

    # Also compare recurrent init / input encoding from a fresh uncached prefix.
    hidden = model.embed(tokens)
    freqs = model.rope.get_freqs_cis(0, tokens.shape[1], hidden.device)
    prelude_out = model._run_layers(
        range(model.cfg.loop_start_layer), hidden, freqs
    )
    input_embeds = prelude_out
    init_state = hashed_normal_state(input_embeds, model_dim=model.cfg.model_dim)
    state = init_state
    for it in range(completed_recurrences):
        state = model._recur(state, input_embeds, freqs, iteration=it)

    cache = model.build_prefix_cache(
        tokens, kind=kind, completed_recurrences=completed_recurrences
    )
    init_cmp = _exact_tensor(cache.hidden, state)
    embeds_cmp = _exact_tensor(cache.input_embeds, input_embeds)
    cont = model.continue_from_cache(
        cache,
        h1_measurement_layers=h1_measurement_layers,
        return_routing=True,
        compute_logits=True,
    )
    assert isinstance(ref, dict) and isinstance(cont, dict)
    hidden_cmp = _exact_tensor(cont["hidden"], ref["hidden"])
    logits_cmp = _exact_tensor(cont["logits"], ref["logits"])
    routing_cmp = _compare_routing_exact(
        cont.get("routing") or {},
        ref.get("routing") or {},
        expected,
    )
    exact_ok = (
        bool(hidden_cmp["exact"])
        and bool(logits_cmp["exact"])
        and bool(routing_cmp["ok"])
        and bool(init_cmp["exact"])
        and bool(embeds_cmp["exact"])
    )
    return {
        "kind": kind,
        "completed_recurrences": completed_recurrences,
        "seq_len": int(tokens.shape[1]),
        "policy_id": POLICY_ID,
        "hidden_states": hidden_cmp,
        "final_logits": logits_cmp,
        "expert_identities_and_weights": routing_cmp,
        "recurrent_initialization_at_boundary": init_cmp,
        "input_encoding": embeds_cmp,
        "cache_seq_len_preserved": cache.seq_len == tokens.shape[1],
        "exact_agreement": exact_ok,
        "ok": exact_ok,
        "adoption_allowed_if_all_exact": exact_ok,
    }


@torch.inference_mode()
def measure_cache_throughput(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    kind: str,
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
    warmup: int = 1,
    repeats: int = 2,
) -> dict[str, Any]:
    """Wall time and peak GPU memory for prefix build + continuation."""
    device = tokens.device
    peak = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    def _one() -> tuple[float, float]:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        cache = model.build_prefix_cache(
            tokens, kind=kind, completed_recurrences=completed_recurrences
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        _ = model.continue_from_cache(
            cache, return_routing=False, compute_logits=True
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        return t1 - t0, t2 - t1

    for _ in range(warmup):
        _one()
    prefix_times: list[float] = []
    cont_times: list[float] = []
    for _ in range(repeats):
        p, c = _one()
        prefix_times.append(p)
        cont_times.append(c)
    if device.type == "cuda":
        peak = int(torch.cuda.max_memory_allocated(device))
    return {
        "kind": kind,
        "seq_len": int(tokens.shape[1]),
        "completed_recurrences": completed_recurrences,
        "prefix_construction_wall_seconds_mean": sum(prefix_times) / len(prefix_times),
        "continuation_wall_seconds_mean": sum(cont_times) / len(cont_times),
        "prefix_samples": prefix_times,
        "continuation_samples": cont_times,
        "peak_gpu_memory_bytes": peak,
        "intervention_batching_enabled": False,
    }


@torch.inference_mode()
def revalidate_h1_h2_path_c(
    model: HuginnMinimal,
    tokens_by_length: dict[int, Tensor],
    *,
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
    measure_throughput: bool = True,
) -> dict[str, Any]:
    """H1 three-layer + H2 full-tail exact revalidation at representative lengths."""
    results: list[dict[str, Any]] = []
    throughput: list[dict[str, Any]] = []
    all_exact = True
    for L in sorted(tokens_by_length):
        tokens = tokens_by_length[L]
        for kind in ("h1_three_layer", "h2_full_tail"):
            row = validate_prefix_cache_exact(
                model,
                tokens,
                kind=kind,
                completed_recurrences=completed_recurrences,
            )
            results.append(row)
            all_exact = all_exact and bool(row["exact_agreement"])
            if measure_throughput:
                throughput.append(
                    measure_cache_throughput(
                        model,
                        tokens,
                        kind=kind,
                        completed_recurrences=completed_recurrences,
                    )
                )
    adopt = all_exact
    return {
        "policy_id": POLICY_ID,
        "completed_recurrences": completed_recurrences,
        "sequence_lengths": sorted(tokens_by_length),
        "validations": results,
        "throughput": throughput,
        "all_exact_agreement": all_exact,
        "prefix_cache_adoption": adopt,
        "prefix_cache_remains_disabled_if_not_exact": not adopt,
        "intervention_batching_enabled": False,
        "ok": True,  # study completed; adoption gated separately
        "scientific_ok": all_exact,
    }
