"""Cached vs uncached validation at recurrence boundary 4 (T005-S2-D).

Compares ``build_prefix_cache`` + ``continue_from_cache`` against an uncached
reference path for state, expert indices, and routing weights.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.functional_reference import (
    align_router_weights,
    bundle_from_module_state,
    reference_route,
)
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.moe import topk_sigmoid_route

BOUNDARY_COMPLETED_RECURRENCES = 4


@torch.inference_mode()
def validate_cache_at_boundary(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    completed_recurrences: int = BOUNDARY_COMPLETED_RECURRENCES,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare H1 cached continuation vs uncached reference at a boundary."""
    if completed_recurrences < 0 or completed_recurrences >= model.cfg.loop_times:
        raise ValueError(
            f"completed_recurrences={completed_recurrences} invalid for "
            f"loop_times={model.cfg.loop_times}"
        )
    n_meas = model.cfg.huginn_recurrent_layers
    ref = model.h1_three_layer_reference(
        tokens,
        h1_measurement_layers=n_meas,
        completed_recurrences=completed_recurrences,
        return_routing=True,
        compute_logits=True,
    )
    cache = model.build_prefix_cache(
        tokens,
        kind="h1_three_layer",
        completed_recurrences=completed_recurrences,
    )
    cont = model.continue_from_cache(
        cache,
        h1_measurement_layers=n_meas,
        return_routing=True,
        compute_logits=True,
    )
    assert isinstance(ref, dict) and isinstance(cont, dict)
    hidden_err = float(
        (cont["hidden"].float() - ref["hidden"].float()).abs().max().item()
    )
    logits_err = float(
        (cont["logits"].float() - ref["logits"].float()).abs().max().item()
    )
    # Expert indices + scores for the measurement-window routing keys.
    idx_ok = True
    score_errs: list[float] = []
    compared_keys: list[dict[str, Any]] = []
    for layer_id in range(
        model.cfg.loop_start_layer,
        model.cfg.loop_start_layer + n_meas,
    ):
        key = ("recurrent", completed_recurrences, layer_id)
        if key not in cont["routing"] or key not in ref["routing"]:
            idx_ok = False
            continue
        c_tr = cont["routing"][key]
        r_tr = ref["routing"][key]
        exact = bool(torch.equal(c_tr.indices, r_tr.indices))
        idx_ok = idx_ok and exact
        serr = float((c_tr.scores.float() - r_tr.scores.float()).abs().max().item())
        score_errs.append(serr)
        compared_keys.append(
            {
                "iteration": completed_recurrences,
                "layer_id": layer_id,
                "indices_exact": exact,
                "scores_max_abs_err": serr,
            }
        )
    scores_ok = all(e <= atol for e in score_errs) if score_errs else False
    return {
        "completed_recurrences": completed_recurrences,
        "prefix_kind": "h1_three_layer",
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
def compare_routing_to_independent_reference(
    model: HuginnMinimal,
    *,
    seed: int = 0,
    seq_len: int = 8,
    n_layers: int = 3,
) -> dict[str, Any]:
    """Compare primary router outputs to ``runtime.references`` formulas."""
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    bundle = bundle_from_module_state(
        model, topk=model.cfg.num_activated_experts, device=device, dtype=dtype
    )
    reports: list[dict[str, Any]] = []
    for i, router in enumerate(bundle.routers[: min(n_layers, len(bundle.routers))]):
        hidden = torch.randn(
            1, seq_len, model.cfg.model_dim, device=device, dtype=dtype
        )
        aligned = align_router_weights(router, device=device, dtype=dtype)
        primary = topk_sigmoid_route(
            hidden,
            aligned.weight,
            n_experts=aligned.weight.shape[0],
            topk=aligned.topk,
        )
        ref_out = reference_route(hidden, aligned)
        idx_ok = bool(torch.equal(primary.indices, ref_out["indices"]))
        score_err = float(
            (primary.scores.float() - ref_out["scores"].float()).abs().max().item()
        )
        reports.append(
            {
                "layer_id": router.layer_id,
                "indices_exact": idx_ok,
                "scores_max_abs_err": score_err,
                "ok": idx_ok and score_err <= 1e-5,
                "device_aligned": ref_out["weight_device"] == ref_out["hidden_device"],
                "dtype_aligned": ref_out["weight_dtype"] == ref_out["hidden_dtype"],
            }
        )
    return {
        "ok": all(bool(r["ok"]) for r in reports),
        "n_layers_checked": len(reports),
        "reports": reports,
        "independent_module": "routerinterp.runtime.references",
        "claims_pretrained_fidelity": False,
    }


def local_boundary4_smoke(*, seed: int = 0) -> dict[str, Any]:
    """CPU-safe smoke: boundary-4 cache EQ on a loop_times=8 tiny fixture."""
    from routerinterp.runtime.config import tiny_fixture_config

    cfg = tiny_fixture_config(loop_times=8)
    model = build_tiny_huginn(seed=seed, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 6))
    cache = validate_cache_at_boundary(
        model, tokens, completed_recurrences=BOUNDARY_COMPLETED_RECURRENCES
    )
    routing = compare_routing_to_independent_reference(model, seed=seed)
    return {
        "ok": bool(cache["ok"]) and bool(routing["ok"]),
        "cache_boundary": cache,
        "routing_vs_reference": routing,
        "boundary_completed_recurrences": BOUNDARY_COMPLETED_RECURRENCES,
        "paid_execution": False,
    }
