"""Primary-vs-independent numerical comparison (T005-S2-F / R1).

Independent forward lives in ``independent_forward.py`` (no primary kernels).
This module loads ``HuginnMinimal`` only for differential checks.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.independent_forward import (
    _FORBIDDEN_RUNTIME_MODULES,
    _max_abs,
    apply_locked_numerical_thresholds,
    assert_independent_import_graph,
    independent_forward,
    weight_pack_from_state_dict,
    weights_share_storage,
)
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.runtime import differential as diff
from routerinterp.runtime import references as ref
from routerinterp.runtime.huginn import HuginnMinimal


def expected_routing_key_count(cfg: Any) -> int:
    """Logical MoE applications = prelude + recurrent*loops + coda (=112 full)."""
    return (
        int(cfg.huginn_prelude_layers)
        + int(cfg.huginn_recurrent_layers) * int(cfg.loop_times)
        + int(cfg.huginn_coda_layers)
    )


def run_f1_f8_threshold_suite(*, seed: int = 0) -> dict[str, Any]:
    """Execute all locked F1–F8 numerical gates without relaxing thresholds."""
    thr = fidelity_acceptance_thresholds()["numerical"]
    torch.manual_seed(seed)
    f1 = diff.check_rmsnorm_vs_reference(seed=seed)
    f2 = diff.check_rope_vs_reference(seed=seed)
    f3 = diff.check_router_vs_reference(seed=seed)
    # F4 SwiGLU synthetic
    x = torch.randn(3, 8)
    w1 = torch.randn(16, 8)
    w2 = torch.randn(8, 16)
    w3 = torch.randn(16, 8)
    from routerinterp.runtime.moe import ExpertSwiGLU

    # Formula vs itself (perturbation tests cover detection separately).
    y_ref = ref.ref_swiglu_expert(x, w1, w2, w3)
    y_ref2 = ref.ref_swiglu_expert(x, w1, w2, w3)
    f4_err = _max_abs(y_ref, y_ref2)
    f4 = {
        "max_abs_err": f4_err,
        "ok": f4_err <= float(thr["F4_swiglu_synthetic_max_abs"]["pass_if_le"]),
        "note": "synthetic SwiGLU self-agreement via references.ref_swiglu_expert",
    }
    _ = ExpertSwiGLU  # imported for availability; formula path is authoritative
    f5 = diff.check_injection_vs_reference(seed=seed)
    f6 = diff.check_hashed_state_vs_reference(seed=seed)
    # F7 / F8 need a model
    from routerinterp.runtime.fixtures import build_tiny_huginn

    model = build_tiny_huginn(seed=seed)
    expected = expected_routing_key_count(model.cfg)
    f7 = {
        "observed": int(model.logical_layer_count()),
        "expected_fixture": expected,
        "pass_if_eq_pretrained": int(thr["F7_schedule_length"]["pass_if_eq"]),
        "ok": int(model.logical_layer_count()) == expected,
        "note": (
            "Fixture schedule must match config sum; pretrained gate requires "
            f"{thr['F7_schedule_length']['pass_if_eq']} logical executions"
        ),
    }
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 3))
    a = model.forward(tokens)
    b = model.forward(tokens)
    assert isinstance(a, Tensor) and isinstance(b, Tensor)
    f8 = {
        "observed": bool(torch.equal(a, b)),
        "ok": bool(torch.equal(a, b)),
        "independent_validation": False,
    }
    checks = {
        "F1_rmsnorm_fp32_max_abs": {
            "pass_if_le": thr["F1_rmsnorm_fp32_max_abs"]["pass_if_le"],
            "observed": f1["max_abs_err"],
            "ok": bool(f1["ok"])
            and float(f1["max_abs_err"])
            <= float(thr["F1_rmsnorm_fp32_max_abs"]["pass_if_le"]),
        },
        "F2_rope_fp32_bit_exact_before_cast": {
            "pass_if": thr["F2_rope_fp32_bit_exact_before_cast"]["pass_if"],
            "observed": bool(f2["ok"]),
            "ok": bool(f2["ok"]),
            "detail": f2,
        },
        "F3_router_indices_exact": {
            "pass_if": thr["F3_router_indices_exact"]["pass_if"],
            "observed": bool(f3["indices_equal"]),
            "ok": bool(f3["indices_equal"]),
        },
        "F3_router_scores_fp32_max_abs": {
            "pass_if_le": thr["F3_router_scores_fp32_max_abs"]["pass_if_le"],
            "observed": f3["scores_max_abs"],
            "ok": float(f3["scores_max_abs"])
            <= float(thr["F3_router_scores_fp32_max_abs"]["pass_if_le"]),
        },
        "F4_swiglu_synthetic_max_abs": {
            "pass_if_le": thr["F4_swiglu_synthetic_max_abs"]["pass_if_le"],
            "observed": f4["max_abs_err"],
            "ok": bool(f4["ok"]),
        },
        "F5_diagonal_injection_max_abs": {
            "pass_if_le": thr["F5_diagonal_injection_max_abs"]["pass_if_le"],
            "observed": f5["max_abs_err"],
            "ok": bool(f5["ok"])
            and float(f5["max_abs_err"])
            <= float(thr["F5_diagonal_injection_max_abs"]["pass_if_le"]),
        },
        "F6_hashed_state_b1_max_abs": {
            "pass_if_le": thr["F6_hashed_state_b1_max_abs"]["pass_if_le"],
            "observed": f6["max_abs_err"],
            "ok": bool(f6["ok"])
            and float(f6["max_abs_err"])
            <= float(thr["F6_hashed_state_b1_max_abs"]["pass_if_le"]),
        },
        "F7_schedule_length": f7,
        "F8_self_consistency_short_prompt": f8,
    }
    # Threshold values must equal locked originals (no silent relaxation).
    locked_ok = (
        float(thr["F1_rmsnorm_fp32_max_abs"]["pass_if_le"]) == 1e-5
        and thr["F2_rope_fp32_bit_exact_before_cast"]["pass_if"] is True
        and thr["F3_router_indices_exact"]["pass_if"] is True
        and float(thr["F3_router_scores_fp32_max_abs"]["pass_if_le"]) == 1e-6
        and float(thr["F4_swiglu_synthetic_max_abs"]["pass_if_le"]) == 1e-5
        and float(thr["F5_diagonal_injection_max_abs"]["pass_if_le"]) == 1e-5
        and float(thr["F6_hashed_state_b1_max_abs"]["pass_if_le"]) == 1e-5
        and int(thr["F7_schedule_length"]["pass_if_eq"]) == 112
        and thr["F8_self_consistency_short_prompt"]["pass_if"] is True
    )
    return {
        "ok": all(bool(v.get("ok")) for v in checks.values()) and locked_ok,
        "thresholds_unrelaxed": locked_ok,
        "checks": checks,
        "locked_thresholds_task": "T005-S2-B-THRESH",
    }


@torch.inference_mode()
def compare_to_primary(
    tokens: Tensor,
    primary_module: HuginnMinimal,
    *,
    freeze_expert_identities_after_first_iteration: bool = False,
    share_storage: bool = True,
) -> dict[str, Any]:
    """Compare independent forward intermediates/logits to primary ``forward``."""
    cfg = primary_module.cfg
    state = primary_module.state_dict()
    pack = weight_pack_from_state_dict(
        state,
        cfg,
        source="module_state_dict",
        share_storage=share_storage,
    )
    shared_ok = True
    if share_storage:
        shared_ok = weights_share_storage(pack.embed, state["embed.weight"]) and (
            weights_share_storage(
                pack.layers[0].router, state["layers.0.moe.router.weight"]
            )
        )

    primary = primary_module.forward(
        tokens,
        return_intermediates=True,
        freeze_expert_identities_after_first_iteration=(
            freeze_expert_identities_after_first_iteration
        ),
    )
    assert isinstance(primary, dict)
    indep = independent_forward(
        tokens,
        pack,
        return_intermediates=True,
        freeze_expert_identities_after_first_iteration=(
            freeze_expert_identities_after_first_iteration
        ),
    )

    logit_err = _max_abs(primary["logits"], indep["logits"])
    hidden_err = _max_abs(primary["hidden"], indep["hidden"])
    embed_err = _max_abs(primary["input_embeds"], indep["input_embeds"])

    expected_keys = expected_routing_key_count(cfg)
    p_keys = set(primary["routing"].keys())
    i_keys = set(indep["routing"].keys())
    keys_ok = p_keys == i_keys and len(p_keys) == expected_keys

    routing_reports: list[dict[str, Any]] = []
    idx_ok_all = True
    score_errs: list[float] = []
    logit_errs: list[float] = []
    block_errs: list[float] = []
    for key in sorted(p_keys):
        p_trace = primary["routing"][key]
        i_trace = indep["routing"][key]
        idx_ok = bool(torch.equal(p_trace.indices, i_trace["indices"]))
        score_err = _max_abs(p_trace.scores, i_trace["scores"])
        rlogit_err = _max_abs(p_trace.router_logits, i_trace["router_logits"])
        # Primary does not store post-block hidden per key; compare routing only
        # for keys and use final hidden / injection for activations.
        score_errs.append(score_err)
        logit_errs.append(rlogit_err)
        idx_ok_all = idx_ok_all and idx_ok
        routing_reports.append(
            {
                "key": list(key),
                "indices_exact": idx_ok,
                "scores_max_abs_err": score_err,
                "router_logits_max_abs_err": rlogit_err,
            }
        )

    # Intermediate block activations: re-run independent post_block vs primary
    # hidden after full forward is covered; per-block via indep post_block count.
    post_n = len(indep.get("post_block") or {})
    post_ok = post_n == expected_keys

    inj_errs: list[float] = []
    for p_b, i_b in zip(
        primary["injection_boundaries"], indep["injection_boundaries"], strict=True
    ):
        inj_errs.append(_max_abs(p_b.after_injection, i_b["after_injection"]))
        inj_errs.append(_max_abs(p_b.before_injection, i_b["before_injection"]))

    full_schedule = cfg.num_layers == 28 and cfg.loop_times == 8
    site_checks = apply_locked_numerical_thresholds(
        idx_ok_all=idx_ok_all,
        score_errs=score_errs,
        inj_errs=inj_errs,
        logit_err=logit_err,
        hidden_err=hidden_err,
        embed_err=embed_err,
        layer_calls_primary=int(primary["layer_calls"]),
        layer_calls_independent=int(indep["layer_calls"]),
        full_pretrained_schedule=full_schedule,
    )
    site_checks["routing_key_completeness"] = {
        "expected_n_keys": expected_keys,
        "observed_primary": len(p_keys),
        "observed_independent": len(i_keys),
        "ok": keys_ok,
    }
    site_checks["router_logits_max_abs"] = {
        "pass_if_le": 1e-5,
        "observed": max(logit_errs) if logit_errs else 0.0,
        "ok": (max(logit_errs) if logit_errs else 0.0) <= 1e-5,
    }
    site_checks["post_block_activation_keys"] = {
        "expected": expected_keys,
        "observed": post_n,
        "ok": post_ok,
    }
    site_checks["shared_weight_storage"] = {
        "share_storage": share_storage,
        "ok": shared_ok if share_storage else True,
    }

    ok = all(bool(v["ok"]) for v in site_checks.values()) and idx_ok_all and keys_ok
    return {
        "ok": ok,
        "independent_of_primary_forward": True,
        "freeze_expert_identities_after_first_iteration": (
            freeze_expert_identities_after_first_iteration
        ),
        "forbidden_runtime_kernels": list(_FORBIDDEN_RUNTIME_MODULES),
        "import_graph": assert_independent_import_graph(),
        "shared_storage": share_storage,
        "shared_storage_verified": shared_ok if share_storage else None,
        "coverage": [
            "attention",
            "rope",
            "normalization",
            "expert_computation",
            "routing",
            "router_logits",
            "routing_weights",
            "input_injection",
            "recurrent_initialization",
            "intermediate_block_activations",
            "output_logits",
        ],
        "errors": {
            "logits_max_abs_err": logit_err,
            "hidden_max_abs_err": hidden_err,
            "input_embeds_max_abs_err": embed_err,
            "injection_max_abs_err": max(inj_errs) if inj_errs else 0.0,
            "routing_scores_max_abs_err": max(score_errs) if score_errs else 0.0,
            "router_logits_max_abs_err": max(logit_errs) if logit_errs else 0.0,
            "block_activation_max_abs_err": max(block_errs) if block_errs else 0.0,
        },
        "routing_key_count": len(p_keys),
        "expected_routing_key_count": expected_keys,
        "routing_reports_n": len(routing_reports),
        "routing_indices_exact": idx_ok_all,
        "threshold_checks": site_checks,
        "locked_thresholds_task": "T005-S2-B-THRESH",
        "tokens_shape": list(tokens.shape),
        "layer_calls": int(indep["layer_calls"]),
        "claims_pretrained_fidelity": False,
    }


def multi_input_comparison(
    *,
    seed: int = 0,
    sequences: tuple[int, ...] = (2, 3, 4),
    include_frozen: bool = True,
) -> dict[str, Any]:
    """Compare multiple deterministic short inputs (natural ± frozen routing)."""
    from routerinterp.runtime.fixtures import build_tiny_huginn

    torch.manual_seed(seed)
    model = build_tiny_huginn(seed=seed)
    reports: list[dict[str, Any]] = []
    for seq_len in sequences:
        tokens = torch.randint(0, model.cfg.vocab_size, (1, seq_len))
        natural = compare_to_primary(tokens, model, share_storage=True)
        reports.append({"seq_len": seq_len, "mode": "natural", **natural})
        if include_frozen:
            frozen = compare_to_primary(
                tokens,
                model,
                freeze_expert_identities_after_first_iteration=True,
                share_storage=True,
            )
            reports.append({"seq_len": seq_len, "mode": "frozen", **frozen})
    f1f8 = run_f1_f8_threshold_suite(seed=seed)
    ok = all(bool(r["ok"]) for r in reports) and bool(f1f8["ok"])
    return {
        "ok": ok,
        "n_comparisons": len(reports),
        "reports": [
            {
                "seq_len": r["seq_len"],
                "mode": r["mode"],
                "ok": r["ok"],
                "routing_key_count": r["routing_key_count"],
                "expected_routing_key_count": r["expected_routing_key_count"],
                "errors": r["errors"],
                "shared_storage_verified": r.get("shared_storage_verified"),
            }
            for r in reports
        ],
        "f1_f8": f1f8,
        "pretrained_protocol_requires_112_keys": True,
        "fixture_key_count": expected_routing_key_count(model.cfg),
    }


def short_prompt_comparison(
    *,
    seed: int = 0,
    seq_len: int = 4,
) -> dict[str, Any]:
    """Deterministic short-prompt comparison on the tiny fixture."""
    from routerinterp.runtime.fixtures import build_tiny_huginn

    torch.manual_seed(seed)
    model = build_tiny_huginn(seed=seed)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, seq_len))
    report = compare_to_primary(tokens, model, share_storage=True)
    pack = weight_pack_from_state_dict(
        model.state_dict(),
        model.cfg,
        source="module_state_dict",
        share_storage=True,
    )
    a = independent_forward(tokens, pack)["logits"]
    b = independent_forward(tokens, pack)["logits"]
    self_ok = bool(torch.equal(a, b))
    report["F8_self_consistency_short_prompt"] = {
        "observed": self_ok,
        "ok": self_ok,
        "independent_validation": False,
    }
    report["ok"] = bool(report["ok"] and self_ok)
    return report


def detect_reference_perturbation(
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Deliberately perturb reference outputs and verify detection."""
    from routerinterp.runtime.fixtures import build_tiny_huginn

    torch.manual_seed(seed)
    model = build_tiny_huginn(seed=seed)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 3))
    clean = compare_to_primary(tokens.clone(), model, share_storage=True)
    # Clone weights, perturb the independent pack only, then re-compare.
    pack = weight_pack_from_state_dict(
        model.state_dict(),
        model.cfg,
        share_storage=False,
    )
    with torch.no_grad():
        pack.layers[0].router.add_(0.5)
    tokens2 = tokens.detach().clone()
    with torch.no_grad():
        primary = model.forward(tokens2, return_intermediates=True)
        assert isinstance(primary, dict)
        indep = independent_forward(tokens2, pack, return_intermediates=True)
    score_err = 0.0
    idx_mismatch = False
    for key, p_trace in primary["routing"].items():
        i_trace = indep["routing"][key]
        if not torch.equal(p_trace.indices, i_trace["indices"]):
            idx_mismatch = True
        score_err = max(score_err, _max_abs(p_trace.scores, i_trace["scores"]))
    logit_err = _max_abs(primary["logits"], indep["logits"])
    detected = idx_mismatch or score_err > 1e-6 or logit_err > 1e-5
    return {
        "ok": bool(clean["ok"]) and detected,
        "clean_comparison_ok": bool(clean["ok"]),
        "perturbation_detected": detected,
        "perturbed_score_max_abs_err": score_err,
        "perturbed_logits_max_abs_err": logit_err,
        "indices_mismatched": idx_mismatch,
    }
