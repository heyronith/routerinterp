"""Primary-vs-independent numerical comparison (T005-S2-F / R1 / S2-G).

Independent forward lives in ``independent_forward.py`` (no primary kernels).
This module loads ``HuginnMinimal`` only for differential checks.

S2-G: capture primary post-block activations via temporary forward hooks;
compare primary ExpertSwiGLU against the independent SwiGLU reference (F4);
negative tests detect deliberately introduced errors.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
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
from routerinterp.runtime.moe import ExpertSwiGLU


def expected_routing_key_count(cfg: Any) -> int:
    """Logical MoE applications = prelude + recurrent*loops + coda (=112 full)."""
    return (
        int(cfg.huginn_prelude_layers)
        + int(cfg.huginn_recurrent_layers) * int(cfg.loop_times)
        + int(cfg.huginn_coda_layers)
    )


def logical_routing_keys(cfg: Any) -> list[tuple[str, int, int]]:
    """Ordered ``(stage, iteration, layer_id)`` keys matching Huginn forward."""
    keys: list[tuple[str, int, int]] = []
    for lid in range(int(cfg.loop_start_layer)):
        keys.append(("prelude", 0, int(lid)))
    for it in range(int(cfg.loop_times)):
        for lid in range(int(cfg.loop_start_layer), int(cfg.loop_end_layer)):
            keys.append(("recurrent", int(it), int(lid)))
    for lid in range(int(cfg.loop_end_layer), int(cfg.num_layers)):
        keys.append(("coda", 0, int(lid)))
    return keys


@contextmanager
def capture_primary_post_blocks(
    model: HuginnMinimal,
) -> Iterator[dict[tuple[str, int, int], Tensor]]:
    """Temporary forward hooks capturing post-block activations per logical key."""
    keys = logical_routing_keys(model.cfg)
    captured: dict[tuple[str, int, int], Tensor] = {}
    idx = [0]
    handles = []

    def _hook(module: Any, _inputs: Any, output: Any) -> None:
        if idx[0] >= len(keys):
            raise RuntimeError("post-block hook fired beyond schedule length")
        key = keys[idx[0]]
        lid = int(getattr(module, "layer_id"))
        if lid != key[2]:
            raise RuntimeError(
                f"hook layer_id={lid} != schedule key layer={key[2]} at {key}"
            )
        tensor = output[0] if isinstance(output, tuple) else output
        if not isinstance(tensor, Tensor):
            raise RuntimeError(f"unexpected hook output type: {type(tensor)}")
        captured[key] = tensor.detach()
        idx[0] += 1

    for layer in model.layers:
        handles.append(layer.register_forward_hook(_hook))
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()
        if idx[0] not in {0, len(keys)}:
            # Partial capture left behind (forward aborted mid-schedule).
            pass


def compare_expert_swiglu_to_reference(*, seed: int = 0) -> dict[str, Any]:
    """F4: primary ``ExpertSwiGLU`` vs ``ref_swiglu_expert`` (not self-agreement)."""
    thr = fidelity_acceptance_thresholds()["numerical"]
    torch.manual_seed(seed)
    n_experts, inter, dim = 4, 16, 8
    experts = ExpertSwiGLU(dim, inter, n_experts)
    group_sizes = [2, 0, 3, 1]
    x = torch.randn(sum(group_sizes), dim)
    y_primary = experts(x, group_sizes)
    w1 = experts.weight1.view(n_experts, inter, dim)
    w2 = experts.weight2.view(n_experts, dim, inter)
    w3 = experts.weight3.view(n_experts, inter, dim)
    outs: list[Tensor] = []
    offset = 0
    for expert_id, size in enumerate(group_sizes):
        if size == 0:
            continue
        chunk = x[offset : offset + size]
        offset += size
        outs.append(
            ref.ref_swiglu_expert(
                chunk, w1[expert_id], w2[expert_id], w3[expert_id]
            )
        )
    y_ref = torch.cat(outs, dim=0) if outs else x
    err = _max_abs(y_primary, y_ref)
    limit = float(thr["F4_swiglu_synthetic_max_abs"]["pass_if_le"])
    return {
        "max_abs_err": err,
        "pass_if_le": limit,
        "ok": err <= limit,
        "comparison": "primary_ExpertSwiGLU_vs_ref_swiglu_expert",
        "group_sizes": group_sizes,
        "n_experts": n_experts,
    }


def detect_f4_perturbation(*, seed: int = 0) -> dict[str, Any]:
    """Negative test: F4 must fail when ExpertSwiGLU weights are perturbed."""
    thr = fidelity_acceptance_thresholds()["numerical"]
    torch.manual_seed(seed)
    n_experts, inter, dim = 4, 16, 8
    experts = ExpertSwiGLU(dim, inter, n_experts)
    group_sizes = [2, 1, 2, 1]
    x = torch.randn(sum(group_sizes), dim)
    # Snapshot clean reference from current weights, then perturb primary.
    w1 = experts.weight1.detach().clone().view(n_experts, inter, dim)
    w2 = experts.weight2.detach().clone().view(n_experts, dim, inter)
    w3 = experts.weight3.detach().clone().view(n_experts, inter, dim)
    outs: list[Tensor] = []
    offset = 0
    for expert_id, size in enumerate(group_sizes):
        if size == 0:
            continue
        chunk = x[offset : offset + size]
        offset += size
        outs.append(
            ref.ref_swiglu_expert(
                chunk, w1[expert_id], w2[expert_id], w3[expert_id]
            )
        )
    y_ref = torch.cat(outs, dim=0)
    with torch.no_grad():
        experts.weight1.add_(0.25)
    y_primary = experts(x, group_sizes)
    err = _max_abs(y_primary, y_ref)
    limit = float(thr["F4_swiglu_synthetic_max_abs"]["pass_if_le"])
    detected = err > limit
    return {
        "ok": detected,
        "perturbation_detected": detected,
        "max_abs_err": err,
        "pass_if_le": limit,
        "comparison": "perturbed_ExpertSwiGLU_vs_clean_ref",
    }


def detect_post_block_perturbation(*, seed: int = 0) -> dict[str, Any]:
    """Negative test: post-block hook comparison must detect activation errors."""
    from routerinterp.runtime.fixtures import build_tiny_huginn

    torch.manual_seed(seed)
    model = build_tiny_huginn(seed=seed)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 3))
    with torch.no_grad():
        clean = compare_to_primary(tokens.clone(), model, share_storage=True)
        pack = weight_pack_from_state_dict(
            model.state_dict(), model.cfg, share_storage=False
        )
        with capture_primary_post_blocks(model) as primary_post:
            _ = model.forward(tokens.clone(), return_intermediates=True)
            primary_snapshot = {k: v.clone() for k, v in primary_post.items()}
        indep = independent_forward(tokens.clone(), pack, return_intermediates=True)
    # Deliberately corrupt one independent post-block activation.
    keys = sorted(indep["post_block"].keys())
    victim = keys[0]
    corrupted = {k: v.clone() for k, v in indep["post_block"].items()}
    corrupted[victim] = corrupted[victim] + 1.0
    block_errs = [
        _max_abs(primary_snapshot[k], corrupted[k])
        for k in primary_snapshot
        if k in corrupted
    ]
    thr = float(
        fidelity_acceptance_thresholds()["numerical"]["F1_rmsnorm_fp32_max_abs"][
            "pass_if_le"
        ]
    )
    # Use the same order-of-magnitude gate as other activation checks (1e-5).
    detected = max(block_errs) > thr
    return {
        "ok": bool(clean["ok"]) and detected,
        "clean_comparison_ok": bool(clean["ok"]),
        "perturbation_detected": detected,
        "max_block_abs_err": max(block_errs) if block_errs else 0.0,
        "victim_key": list(victim),
        "n_primary_hooks": len(primary_snapshot),
        "n_independent_keys": len(indep["post_block"]),
    }


def run_f1_f8_threshold_suite(*, seed: int = 0) -> dict[str, Any]:
    """Execute all locked F1–F8 numerical gates without relaxing thresholds."""
    thr = fidelity_acceptance_thresholds()["numerical"]
    torch.manual_seed(seed)
    f1 = diff.check_rmsnorm_vs_reference(seed=seed)
    f2 = diff.check_rope_vs_reference(seed=seed)
    f3 = diff.check_router_vs_reference(seed=seed)
    f4 = compare_expert_swiglu_to_reference(seed=seed)
    f5 = diff.check_injection_vs_reference(seed=seed)
    f6 = diff.check_hashed_state_vs_reference(seed=seed)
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
            "comparison": f4["comparison"],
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
        "f4_primary_vs_reference": f4,
    }


def _finite_check(name: str, tensor: Tensor) -> dict[str, Any]:
    finite = bool(torch.isfinite(tensor.float()).all().item())
    return {"name": name, "finite": finite, "ok": finite, "shape": list(tensor.shape)}


@torch.no_grad()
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

    with capture_primary_post_blocks(primary_module) as primary_post:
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
    post_keys = set(primary_post.keys())
    i_post = set((indep.get("post_block") or {}).keys())
    keys_ok = (
        p_keys == i_keys == post_keys == i_post and len(p_keys) == expected_keys
    )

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
        block_err = _max_abs(primary_post[key], indep["post_block"][key])
        score_errs.append(score_err)
        logit_errs.append(rlogit_err)
        block_errs.append(block_err)
        idx_ok_all = idx_ok_all and idx_ok
        routing_reports.append(
            {
                "key": list(key),
                "indices_exact": idx_ok,
                "scores_max_abs_err": score_err,
                "router_logits_max_abs_err": rlogit_err,
                "post_block_max_abs_err": block_err,
            }
        )

    post_ok = (
        len(primary_post) == expected_keys
        and len(indep.get("post_block") or {}) == expected_keys
        and (
            max(block_errs) if block_errs else 0.0
        )
        <= float(
            fidelity_acceptance_thresholds()["numerical"]["F1_rmsnorm_fp32_max_abs"][
                "pass_if_le"
            ]
        )
    )

    inj_errs: list[float] = []
    for p_b, i_b in zip(
        primary["injection_boundaries"], indep["injection_boundaries"], strict=True
    ):
        inj_errs.append(_max_abs(p_b.after_injection, i_b["after_injection"]))
        inj_errs.append(_max_abs(p_b.before_injection, i_b["before_injection"]))

    finite_checks = [
        _finite_check("primary_logits", primary["logits"]),
        _finite_check("independent_logits", indep["logits"]),
        _finite_check("primary_hidden", primary["hidden"]),
        _finite_check("independent_hidden", indep["hidden"]),
    ]
    for key, tensor in primary_post.items():
        finite_checks.append(_finite_check(f"primary_post:{key}", tensor))
    finite_ok = all(bool(c["ok"]) for c in finite_checks)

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
        "observed_primary_post_hooks": len(post_keys),
        "observed_independent_post_block": len(i_post),
        "ok": keys_ok,
    }
    site_checks["router_logits_max_abs"] = {
        "pass_if_le": 1e-5,
        "observed": max(logit_errs) if logit_errs else 0.0,
        "ok": (max(logit_errs) if logit_errs else 0.0) <= 1e-5,
    }
    site_checks["post_block_activation_keys"] = {
        "expected": expected_keys,
        "observed_hooks": len(primary_post),
        "observed_independent": len(indep.get("post_block") or {}),
        "max_abs_err": max(block_errs) if block_errs else 0.0,
        "ok": post_ok and keys_ok,
        "capture_method": "temporary_forward_hooks",
    }
    site_checks["shared_weight_storage"] = {
        "share_storage": share_storage,
        "ok": shared_ok if share_storage else True,
    }
    site_checks["finite_outputs"] = {
        "ok": finite_ok,
        "n_checks": len(finite_checks),
    }

    ok = (
        all(bool(v["ok"]) for v in site_checks.values())
        and idx_ok_all
        and keys_ok
        and finite_ok
    )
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
            "post_block_forward_hooks",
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
        "routing_reports": routing_reports,
        "routing_indices_exact": idx_ok_all,
        "threshold_checks": site_checks,
        "finite_checks_ok": finite_ok,
        "locked_thresholds_task": "T005-S2-B-THRESH",
        "tokens_shape": list(tokens.shape),
        "layer_calls": int(indep["layer_calls"]),
        "claims_pretrained_fidelity": False,
        "post_block_capture_method": "temporary_forward_hooks",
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
                "finite_checks_ok": r.get("finite_checks_ok"),
                "post_block_capture_method": r.get("post_block_capture_method"),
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
