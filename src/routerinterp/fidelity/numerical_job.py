"""Numerical-fidelity remote job body and local acceptance (T005-S2-F-R1 / S2-G).

Runs multi-input natural/frozen comparisons against an independent forward that
shares checkpoint weight storage. Pretrained path expects 112 routing keys.
Preserves raw comparison results even when acceptance fails.
"""

from __future__ import annotations

from typing import Any

import torch

from routerinterp.fidelity.numerical_compare import (
    compare_to_primary,
    detect_f4_perturbation,
    detect_post_block_perturbation,
    detect_reference_perturbation,
    expected_routing_key_count,
    multi_input_comparison,
    run_f1_f8_threshold_suite,
)
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.huginn import HuginnMinimal

PRETRAINED_EXPECTED_KEYS = 112
DETERMINISTIC_SEEDS = (0, 1, 2)
SEQ_LENS = (2, 3, 4)


def accept_numerical_remote_result(remote: dict[str, Any]) -> None:
    """Raise if remote numerical fidelity result fails acceptance.

    Callers must already have archived ``remote`` / ``raw_comparison`` before
    invoking this gate so raw results survive acceptance failure.
    """
    if not isinstance(remote, dict):
        raise RuntimeError(f"remote numerical job failed: {remote!r}")
    if remote.get("raw_comparison") is None and remote.get("reports") is None:
        raise RuntimeError("raw comparison results missing from remote payload")
    if remote.get("status") != "ok":
        raise RuntimeError(f"remote numerical job failed: {remote!r}")
    if remote.get("acceptance", {}).get("all_passed") is not True:
        raise RuntimeError(f"numerical acceptance failed: {remote.get('acceptance')!r}")
    if remote.get("f1_f8", {}).get("ok") is not True:
        raise RuntimeError(f"F1–F8 suite failed: {remote.get('f1_f8')!r}")
    if remote.get("f1_f8", {}).get("thresholds_unrelaxed") is not True:
        raise RuntimeError("locked numerical thresholds were relaxed")
    keys = int(remote.get("routing_key_count") or 0)
    expected = int(remote.get("expected_routing_key_count") or 0)
    if keys != expected:
        raise RuntimeError(f"routing keys {keys} != expected {expected}")
    if remote.get("pretrained") and expected != PRETRAINED_EXPECTED_KEYS:
        raise RuntimeError(
            "pretrained expected keys must be "
            f"{PRETRAINED_EXPECTED_KEYS}, got {expected}"
        )
    placement = remote.get("placement") or {}
    if remote.get("pretrained"):
        if placement.get("l40s") is not True:
            raise RuntimeError(f"L40S placement failed: {placement!r}")
        if placement.get("bf16") is not True:
            raise RuntimeError(f"BF16 placement failed: {placement!r}")
    if remote.get("acceptance", {}).get("finite_outputs") is not True:
        raise RuntimeError("non-finite outputs in numerical comparison")
    if remote.get("negative_tests", {}).get("ok") is not True:
        raise RuntimeError(
            f"negative detection tests failed: {remote.get('negative_tests')!r}"
        )


def _summarize_report(rep: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe summary; keeps raw errors/threshold results for archival."""
    return {
        "seed": rep.get("seed"),
        "seq_len": rep.get("seq_len"),
        "mode": rep.get("mode"),
        "ok": rep["ok"],
        "routing_key_count": rep["routing_key_count"],
        "expected_routing_key_count": rep["expected_routing_key_count"],
        "errors": rep["errors"],
        "shared_storage_verified": rep.get("shared_storage_verified"),
        "finite_checks_ok": rep.get("finite_checks_ok"),
        "post_block_capture_method": rep.get("post_block_capture_method"),
        "threshold_checks": {
            k: {
                "ok": bool(v.get("ok")),
                **{
                    kk: vv
                    for kk, vv in v.items()
                    if kk != "ok" and not isinstance(vv, torch.Tensor)
                },
            }
            for k, v in (rep.get("threshold_checks") or {}).items()
        },
        "routing_reports": rep.get("routing_reports"),
        "threshold_checks_ok": all(
            bool(v.get("ok")) for v in (rep.get("threshold_checks") or {}).values()
        ),
    }


def run_numerical_comparison_on_model(
    model: HuginnMinimal,
    *,
    pretrained: bool,
    seeds: tuple[int, ...] = DETERMINISTIC_SEEDS,
    seq_lens: tuple[int, ...] = SEQ_LENS,
) -> dict[str, Any]:
    """Multi-seed natural+frozen comparisons with shared weights."""
    expected = expected_routing_key_count(model.cfg)
    if pretrained and expected != PRETRAINED_EXPECTED_KEYS:
        raise RuntimeError(
            f"pretrained schedule must yield {PRETRAINED_EXPECTED_KEYS} keys; "
            f"cfg yields {expected}"
        )
    reports: list[dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        for seq_len in seq_lens:
            device = next(model.parameters()).device
            tokens = torch.randint(
                0, model.cfg.vocab_size, (1, seq_len), device=device
            )
            for frozen in (False, True):
                rep = compare_to_primary(
                    tokens,
                    model,
                    freeze_expert_identities_after_first_iteration=frozen,
                    share_storage=True,
                )
                reports.append(
                    {
                        "seed": seed,
                        "seq_len": seq_len,
                        "mode": "frozen" if frozen else "natural",
                        **rep,
                    }
                )
    f1f8 = run_f1_f8_threshold_suite(seed=0)
    pert = detect_reference_perturbation(seed=0)
    f4_neg = detect_f4_perturbation(seed=0)
    post_neg = detect_post_block_perturbation(seed=0)
    negative = {
        "reference_perturbation": pert,
        "f4_perturbation": f4_neg,
        "post_block_perturbation": post_neg,
        "ok": bool(pert.get("ok"))
        and bool(f4_neg.get("ok"))
        and bool(post_neg.get("ok")),
    }
    summaries = [_summarize_report(r) for r in reports]
    all_cmp_ok = all(bool(r["ok"]) for r in reports)
    finite_ok = all(bool(r.get("finite_checks_ok")) for r in reports)
    acceptance = {
        "all_passed": (
            all_cmp_ok
            and bool(f1f8["ok"])
            and bool(pert["ok"])
            and bool(negative["ok"])
            and finite_ok
        ),
        "n_comparisons": len(reports),
        "routing_keys_verified": all(
            int(r["routing_key_count"]) == expected for r in reports
        ),
        "shared_storage": all(bool(r.get("shared_storage_verified")) for r in reports),
        "natural_and_frozen": True,
        "post_block_hooks": all(
            r.get("post_block_capture_method") == "temporary_forward_hooks"
            for r in reports
        ),
        "perturbation_detection_ok": bool(pert["ok"]),
        "negative_tests_ok": bool(negative["ok"]),
        "f1_f8_ok": bool(f1f8["ok"]),
        "thresholds_unrelaxed": bool(f1f8["thresholds_unrelaxed"]),
        "finite_outputs": finite_ok,
        "pretrained": pretrained,
        "expected_routing_key_count": expected,
    }
    raw_comparison = {
        "reports": summaries,
        "f1_f8": f1f8,
        "perturbation": pert,
        "negative_tests": negative,
        "locked_thresholds": fidelity_acceptance_thresholds()["numerical"],
    }
    return {
        "status": "ok" if acceptance["all_passed"] else "failed",
        "pretrained": pretrained,
        "routing_key_count": expected,
        "expected_routing_key_count": expected,
        "acceptance": acceptance,
        "reports": summaries,
        "raw_comparison": raw_comparison,
        "f1_f8": f1f8,
        "perturbation": pert,
        "negative_tests": negative,
        "locked_thresholds": fidelity_acceptance_thresholds()["numerical"],
        "claims_pretrained_fidelity": False,
        "preserve_raw_on_failure": True,
    }


def run_local_synthetic_numerical_job() -> dict[str, Any]:
    """CPU fixture numerical job (not pretrained fidelity)."""
    model = build_tiny_huginn(seed=0)
    out = run_numerical_comparison_on_model(model, pretrained=False)
    out["fixture"] = True
    out["multi_input_protocol"] = multi_input_comparison(seed=0)
    return out


def pretrained_numerical_protocol() -> dict[str, Any]:
    """Acceptance contract for the Modal pretrained numerical campaign."""
    cfg = HuginnRuntimeConfig()
    return {
        "task_id": "T005-S2-G-PRETRAINED-PROTOCOL",
        "expected_routing_keys": PRETRAINED_EXPECTED_KEYS,
        "cfg_logical_layers": expected_routing_key_count(cfg),
        "require_shared_weight_storage": True,
        "require_natural_and_frozen": True,
        "require_router_logits": True,
        "require_routing_weights": True,
        "require_injection_boundaries": True,
        "require_intermediate_block_keys": True,
        "require_post_block_forward_hooks": True,
        "require_final_logits": True,
        "require_f1_f8_unrelaxed": True,
        "require_f4_primary_vs_reference": True,
        "require_perturbation_detection": True,
        "require_negative_f4_and_post_block": True,
        "require_finite_outputs": True,
        "require_l40s_bf16": True,
        "deterministic_seeds": list(DETERMINISTIC_SEEDS),
        "seq_lens": list(SEQ_LENS),
        "no_checkpoint_redownload": True,
        "ok": expected_routing_key_count(cfg) == PRETRAINED_EXPECTED_KEYS,
    }
