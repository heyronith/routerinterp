"""Cached vs uncached validation at recurrence boundary 4 (T005-S2-D-R1).

Validates both H1 and H2 PrefixCache continuations at
``completed_recurrences=4``, and compares recurrent-core post-attention
activations/routing to independent ``runtime.references`` formulas (not
synthetic prelude randn).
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


@torch.inference_mode()
def validate_cache_at_boundary(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    kind: str = "h1_three_layer",
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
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

    n_meas = model.cfg.huginn_recurrent_layers
    if kind == "h1_three_layer":
        ref_out = model.h1_three_layer_reference(
            tokens,
            h1_measurement_layers=n_meas,
            completed_recurrences=completed_recurrences,
            return_routing=True,
            compute_logits=True,
        )
    else:
        ref_out = uncached_h2_reference(
            model,
            tokens,
            completed_recurrences=completed_recurrences,
            return_routing=True,
            compute_logits=True,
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
    idx_ok = True
    score_errs: list[float] = []
    compared_keys: list[dict[str, Any]] = []
    cont_routing = cont.get("routing") or {}
    ref_routing = ref_out.get("routing") or {}
    # Compare only continuation-window keys (prefix loops are not re-emitted
    # by continue_from_cache; uncached refs may still record them).
    for key in sorted(cont_routing.keys(), key=lambda k: (k[0], k[1], k[2])):
        if key not in ref_routing:
            idx_ok = False
            compared_keys.append(
                {
                    "key": list(key),
                    "indices_exact": False,
                    "scores_max_abs_err": None,
                    "missing_in_reference": True,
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
    return {
        "completed_recurrences": completed_recurrences,
        "prefix_kind": kind,
        "hidden_max_abs_err": hidden_err,
        "logits_max_abs_err": logits_err,
        "indices_exact": idx_ok,
        "scores_max_abs_err": max(score_errs) if score_errs else None,
        "routing_keys_compared": compared_keys,
        "ok": (hidden_err <= atol and logits_err <= atol and idx_ok and scores_ok),
        "atol": atol,
        "cache_seq_len_preserved": cache.seq_len == tokens.shape[1],
    }


@torch.inference_mode()
def compare_recurrent_core_to_independent_reference(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
    n_layers: int | None = None,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Route actual recurrent-core post-attention activations via references.py.

    Captures post-attention activations from recurrent layers (not synthetic
    prelude ``randn``), applies ``ref_rmsnorm_affine`` + ``ref_topk_sigmoid_route``,
    and compares against the runtime MoE router on the same activations.
    """
    if tokens.ndim != 2:
        raise ValueError("tokens must be B×L")
    if completed_recurrences < 0 or completed_recurrences >= model.cfg.loop_times:
        raise ValueError("completed_recurrences out of range for measurement window")
    n_check = model.cfg.huginn_recurrent_layers if n_layers is None else int(n_layers)
    n_check = min(n_check, model.cfg.huginn_recurrent_layers)

    hidden = model.embed(tokens)
    seq_len = tokens.shape[1]
    freqs_cis = model.rope.get_freqs_cis(0, seq_len, hidden.device)
    hidden = model._run_layers(range(model.cfg.loop_start_layer), hidden, freqs_cis)
    input_embeds = hidden
    state = hashed_normal_state(input_embeds, model_dim=model.cfg.model_dim)
    for it in range(completed_recurrences):
        state = model._recur(state, input_embeds, freqs_cis, iteration=it)
    # Measurement window at boundary: inject then walk recurrent layers.
    state = model.input_injection(state, input_embeds)
    reports: list[dict[str, Any]] = []
    start = model.cfg.loop_start_layer
    for offset in range(n_check):
        layer_id = start + offset
        layer = model.layers[layer_id]
        post_attn = layer.attention(state, freqs_cis)
        # Independent source-derived route on actual post-attn activation.
        gamma = layer.moe.norm.weight
        x_ref = ref.ref_rmsnorm_affine(post_attn, gamma, eps=layer.moe.norm.eps)
        scores_ref, indices_ref, _logits = ref.ref_topk_sigmoid_route(
            x_ref,
            layer.moe.router.weight,
            topk=layer.moe.topk,
        )
        # Runtime primary path on the same post-attn activation.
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
        # Advance state through the full layer for subsequent layers.
        state = layer.moe(post_attn)
    return {
        "ok": all(bool(r["ok"]) for r in reports),
        "n_layers_checked": len(reports),
        "completed_recurrences": completed_recurrences,
        "reports": reports,
        "independent_module": "routerinterp.runtime.references",
        "activation_source": "recurrent_core_post_attention",
        "claims_pretrained_fidelity": False,
    }


# Back-compat alias used by earlier S2-D prepare code.
compare_routing_to_independent_reference = (
    compare_recurrent_core_to_independent_reference
)


def validate_h1_and_h2_at_boundary4(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Validate both H1 and H2 cached continuations at boundary 4."""
    h1 = validate_cache_at_boundary(
        model,
        tokens,
        kind="h1_three_layer",
        completed_recurrences=BOUNDARY_COMPLETED_RECURRENCES,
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
        atol=atol,
    )
    return {
        "ok": bool(h1["ok"]) and bool(h2["ok"]) and bool(routing["ok"]),
        "h1_cache_boundary": h1,
        "h2_cache_boundary": h2,
        "routing_vs_reference": routing,
        "boundary_completed_recurrences": BOUNDARY_COMPLETED_RECURRENCES,
    }


def local_boundary4_smoke(*, seed: int = 0) -> dict[str, Any]:
    """CPU-safe smoke: H1+H2 boundary-4 cache EQ + recurrent-core routing."""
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
        "paid_execution": False,
    }
