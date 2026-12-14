"""Cached vs uncached validation at recurrence boundary 4 (T005-S2-E).

Validates the actual **three-layer** H1 window and full H2 tail at
``completed_recurrences=4``, including expected routing-key completeness.
Compares recurrent-core post-attention activations/routing to independent
``runtime.references`` formulas (not synthetic prelude randn).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.runtime import references as ref
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.huginn import HuginnMinimal, hashed_normal_state
from routerinterp.runtime.moe import topk_sigmoid_route

BOUNDARY_COMPLETED_RECURRENCES = 4
H1_MEASUREMENT_LAYERS = 3


def expected_h1_routing_keys(
    model: HuginnMinimal,
    *,
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
    h1_measurement_layers: int = H1_MEASUREMENT_LAYERS,
) -> list[tuple[str, int, int]]:
    """Expected continuation routing keys for the three-layer H1 window."""
    start = model.cfg.loop_start_layer
    n = min(h1_measurement_layers, model.cfg.huginn_recurrent_layers)
    return [("recurrent", completed_recurrences, start + i) for i in range(n)]


def expected_h2_routing_keys(
    model: HuginnMinimal,
    *,
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
) -> list[tuple[str, int, int]]:
    """Expected continuation routing keys for the full H2 tail + coda."""
    keys: list[tuple[str, int, int]] = []
    for it in range(completed_recurrences, model.cfg.loop_times):
        for lid in range(model.cfg.loop_start_layer, model.cfg.loop_end_layer):
            keys.append(("recurrent", it, lid))
    for lid in range(model.cfg.loop_end_layer, model.cfg.num_layers):
        keys.append(("coda", 0, lid))
    return keys


@torch.inference_mode()
def uncached_h2_reference(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    completed_recurrences: int,
    return_routing: bool = True,
    compute_logits: bool = True,
) -> dict[str, Any]:
    """Independent uncached H2 full-tail path after ``completed_recurrences``."""
    if tokens.ndim != 2:
        raise ValueError("tokens must be B×L")
    if completed_recurrences < 0 or completed_recurrences > model.cfg.loop_times:
        raise ValueError("completed_recurrences out of range")
    hidden = model.embed(tokens)
    seq_len = tokens.shape[1]
    freqs_cis = model.rope.get_freqs_cis(0, seq_len, hidden.device)
    hidden = model._run_layers(range(model.cfg.loop_start_layer), hidden, freqs_cis)
    input_embeds = hidden
    state = hashed_normal_state(input_embeds, model_dim=model.cfg.model_dim)
    routing: dict[Any, Any] = {}
    boundaries: list[Any] = []
    for it in range(completed_recurrences):
        state = model._recur(
            state,
            input_embeds,
            freqs_cis,
            iteration=it,
            routing=routing if return_routing else None,
            record_boundaries=boundaries if return_routing else None,
        )
    for it in range(completed_recurrences, model.cfg.loop_times):
        state = model._recur(
            state,
            input_embeds,
            freqs_cis,
            iteration=it,
            routing=routing if return_routing else None,
            record_boundaries=boundaries if return_routing else None,
        )
    hidden = model._run_layers(
        range(model.cfg.loop_end_layer, model.cfg.num_layers),
        state,
        freqs_cis,
        stage="coda",
        iteration=0,
        routing=routing if return_routing else None,
    )
    out: dict[str, Any] = {
        "hidden": hidden,
        "seq_len": seq_len,
    }
    if return_routing:
        out["routing"] = routing
        out["injection_boundaries"] = boundaries
    if compute_logits:
        out["logits"] = model.output(model.final_norm(hidden)).float()
    return out


def _compare_expected_routing(
    *,
    cont_routing: dict[Any, Any],
    ref_routing: dict[Any, Any],
    expected_keys: list[tuple[str, int, int]],
    atol: float,
) -> dict[str, Any]:
    missing_cont = [list(k) for k in expected_keys if k not in cont_routing]
    missing_ref = [list(k) for k in expected_keys if k not in ref_routing]
    unexpected = [list(k) for k in cont_routing.keys() if k not in set(expected_keys)]
    idx_ok = True
    score_errs: list[float] = []
    compared_keys: list[dict[str, Any]] = []
    for key in expected_keys:
        if key not in cont_routing or key not in ref_routing:
            idx_ok = False
            compared_keys.append(
                {
                    "key": list(key),
                    "indices_exact": False,
                    "scores_max_abs_err": None,
                    "missing": True,
                }
            )
            continue
        c_tr = cont_routing[key]
        r_tr = ref_routing[key]
        exact = bool(torch.equal(c_tr.indices, r_tr.indices))
        idx_ok = idx_ok and exact
        serr = float((c_tr.scores.float() - r_tr.scores.float()).abs().max().item())
        score_errs.append(serr)
        compared_keys.append(
            {
                "key": list(key),
                "indices_exact": exact,
                "scores_max_abs_err": serr,
            }
        )
    scores_ok = all(e <= atol for e in score_errs) if score_errs else False
    completeness_ok = not missing_cont and not missing_ref and not unexpected
    return {
        "indices_exact": idx_ok,
        "scores_max_abs_err": max(score_errs) if score_errs else None,
        "scores_ok": scores_ok,
        "routing_keys_compared": compared_keys,
        "expected_n_keys": len(expected_keys),
        "observed_n_keys": len(cont_routing),
        "missing_in_cached": missing_cont,
        "missing_in_reference": missing_ref,
        "unexpected_in_cached": unexpected,
        "routing_key_completeness_ok": completeness_ok,
        "ok": idx_ok and scores_ok and completeness_ok,
    }


@torch.inference_mode()
def validate_cache_at_boundary(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    kind: str = "h1_three_layer",
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
    h1_measurement_layers: int = H1_MEASUREMENT_LAYERS,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare cached continuation vs uncached reference at a boundary."""
    if kind not in {"h1_three_layer", "h2_full_tail"}:
        raise ValueError(f"unknown cache kind: {kind}")
    if completed_recurrences < 0 or completed_recurrences > model.cfg.loop_times:
        raise ValueError(
            f"completed_recurrences={completed_recurrences} invalid for "
            f"loop_times={model.cfg.loop_times}"
        )
    if kind == "h1_three_layer" and completed_recurrences >= model.cfg.loop_times:
        raise ValueError("H1 continuation beyond final recurrence")

    n_meas = min(h1_measurement_layers, model.cfg.huginn_recurrent_layers)
    if kind == "h1_three_layer":
        ref_out = model.h1_three_layer_reference(
            tokens,
            h1_measurement_layers=n_meas,
            completed_recurrences=completed_recurrences,
            return_routing=True,
            compute_logits=True,
        )
        expected = expected_h1_routing_keys(
            model,
            completed_recurrences=completed_recurrences,
            h1_measurement_layers=n_meas,
        )
    else:
        ref_out = uncached_h2_reference(
            model,
            tokens,
            completed_recurrences=completed_recurrences,
            return_routing=True,
            compute_logits=True,
        )
        expected = expected_h2_routing_keys(
            model, completed_recurrences=completed_recurrences
        )
    cache = model.build_prefix_cache(
        tokens,
        kind=kind,
        completed_recurrences=completed_recurrences,
    )
    cont = model.continue_from_cache(
        cache,
        h1_measurement_layers=n_meas,
        return_routing=True,
        compute_logits=True,
    )
    assert isinstance(ref_out, dict) and isinstance(cont, dict)
    hidden_err = float(
        (cont["hidden"].float() - ref_out["hidden"].float()).abs().max().item()
    )
    logits_err = float(
        (cont["logits"].float() - ref_out["logits"].float()).abs().max().item()
    )
    routing_cmp = _compare_expected_routing(
        cont_routing=cont.get("routing") or {},
        ref_routing=ref_out.get("routing") or {},
        expected_keys=expected,
        atol=atol,
    )
    return {
        "completed_recurrences": completed_recurrences,
        "prefix_kind": kind,
        "h1_measurement_layers": n_meas if kind == "h1_three_layer" else None,
        "hidden_max_abs_err": hidden_err,
        "logits_max_abs_err": logits_err,
        "indices_exact": routing_cmp["indices_exact"],
        "scores_max_abs_err": routing_cmp["scores_max_abs_err"],
        "routing_keys_compared": routing_cmp["routing_keys_compared"],
        "expected_n_keys": routing_cmp["expected_n_keys"],
        "observed_n_keys": routing_cmp["observed_n_keys"],
        "routing_key_completeness_ok": routing_cmp["routing_key_completeness_ok"],
        "missing_in_cached": routing_cmp["missing_in_cached"],
        "unexpected_in_cached": routing_cmp["unexpected_in_cached"],
        "ok": (hidden_err <= atol and logits_err <= atol and bool(routing_cmp["ok"])),
        "atol": atol,
        "cache_seq_len_preserved": cache.seq_len == tokens.shape[1],
    }


@torch.inference_mode()
def compare_recurrent_core_to_independent_reference(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
    n_layers: int = H1_MEASUREMENT_LAYERS,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Route actual recurrent-core post-attention activations via references.py."""
    if tokens.ndim != 2:
        raise ValueError("tokens must be B×L")
    if completed_recurrences < 0 or completed_recurrences >= model.cfg.loop_times:
        raise ValueError("completed_recurrences out of range for measurement window")
    n_check = min(int(n_layers), model.cfg.huginn_recurrent_layers)

    hidden = model.embed(tokens)
    seq_len = tokens.shape[1]
    freqs_cis = model.rope.get_freqs_cis(0, seq_len, hidden.device)
    hidden = model._run_layers(range(model.cfg.loop_start_layer), hidden, freqs_cis)
    input_embeds = hidden
    state = hashed_normal_state(input_embeds, model_dim=model.cfg.model_dim)
    for it in range(completed_recurrences):
        state = model._recur(state, input_embeds, freqs_cis, iteration=it)
    state = model.input_injection(state, input_embeds)
    reports: list[dict[str, Any]] = []
    start = model.cfg.loop_start_layer
    for offset in range(n_check):
        layer_id = start + offset
        layer = model.layers[layer_id]
        post_attn = layer.attention(state, freqs_cis)
        gamma = layer.moe.norm.weight
        x_ref = ref.ref_rmsnorm_affine(post_attn, gamma, eps=layer.moe.norm.eps)
        scores_ref, indices_ref, _logits = ref.ref_topk_sigmoid_route(
            x_ref,
            layer.moe.router.weight,
            topk=layer.moe.topk,
        )
        primary = topk_sigmoid_route(
            layer.moe.norm(post_attn),
            layer.moe.router.weight,
            n_experts=layer.moe.n_experts,
            topk=layer.moe.topk,
        )
        idx_ok = bool(torch.equal(primary.indices, indices_ref))
        score_err = float(
            (primary.scores.float() - scores_ref.float()).abs().max().item()
        )
        reports.append(
            {
                "layer_id": layer_id,
                "iteration": completed_recurrences,
                "indices_exact": idx_ok,
                "scores_max_abs_err": score_err,
                "ok": idx_ok and score_err <= atol,
                "activation_source": "recurrent_core_post_attention",
                "not_synthetic_prelude": True,
            }
        )
        state = layer.moe(post_attn)
    return {
        "ok": all(bool(r["ok"]) for r in reports),
        "n_layers_checked": len(reports),
        "h1_measurement_layers": H1_MEASUREMENT_LAYERS,
        "completed_recurrences": completed_recurrences,
        "reports": reports,
        "independent_module": "routerinterp.runtime.references",
        "activation_source": "recurrent_core_post_attention",
        "claims_pretrained_fidelity": False,
    }


compare_routing_to_independent_reference = (
    compare_recurrent_core_to_independent_reference
)


def validate_h1_and_h2_at_boundary4(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Validate three-layer H1 and full H2 cached continuations at boundary 4."""
    h1 = validate_cache_at_boundary(
        model,
        tokens,
        kind="h1_three_layer",
        completed_recurrences=BOUNDARY_COMPLETED_RECURRENCES,
        h1_measurement_layers=H1_MEASUREMENT_LAYERS,
        atol=atol,
    )
    h2 = validate_cache_at_boundary(
        model,
        tokens,
        kind="h2_full_tail",
        completed_recurrences=BOUNDARY_COMPLETED_RECURRENCES,
        atol=atol,
    )
    routing = compare_recurrent_core_to_independent_reference(
        model,
        tokens,
        completed_recurrences=BOUNDARY_COMPLETED_RECURRENCES,
        n_layers=H1_MEASUREMENT_LAYERS,
        atol=atol,
    )
    return {
        "ok": bool(h1["ok"]) and bool(h2["ok"]) and bool(routing["ok"]),
        "h1_cache_boundary": h1,
        "h2_cache_boundary": h2,
        "routing_vs_reference": routing,
        "boundary_completed_recurrences": BOUNDARY_COMPLETED_RECURRENCES,
        "h1_measurement_layers": H1_MEASUREMENT_LAYERS,
    }


def local_boundary4_smoke(*, seed: int = 0) -> dict[str, Any]:
    """CPU-safe smoke: H1 three-layer + H2 full-tail @4 + recurrent-core routing."""
    from routerinterp.runtime.config import tiny_fixture_config

    cfg = tiny_fixture_config(loop_times=8)
    model = build_tiny_huginn(seed=seed, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 6))
    bundle = validate_h1_and_h2_at_boundary4(model, tokens)
    return {
        "ok": bool(bundle["ok"]),
        "cache_boundary": bundle["h1_cache_boundary"],
        "h1_cache_boundary": bundle["h1_cache_boundary"],
        "h2_cache_boundary": bundle["h2_cache_boundary"],
        "routing_vs_reference": bundle["routing_vs_reference"],
        "boundary_completed_recurrences": BOUNDARY_COMPLETED_RECURRENCES,
        "h1_measurement_layers": H1_MEASUREMENT_LAYERS,
        "paid_execution": False,
    }
