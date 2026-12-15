"""ITR-01-R1-A — Differential study execution readiness ($0).

Preserves verified F1 and F5 evidence from ITR-01-R1. Does not overwrite
historical results or relax acceptance criteria. No GPU / no T006.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.behavioral_carryover import (
    AGREEMENT_MIN,
    build_behavioral_carryover_prepare_report,
    evaluate_carryover_agreement_gates,
)
from routerinterp.fidelity.differential_harness import (
    EXPECTED_ROUTING_SITES,
    enumerate_routing_sites,
    harness_metric_manifest,
)
from routerinterp.fidelity.differential_study import (
    PATHS,
    backend_lock_specification,
    build_differential_study_prepare_report,
    cost_envelope_differential_study,
    path_runtime_config,
    preregistered_floor_criterion,
)
from routerinterp.fidelity.floor_acceptance import (
    aggregate_site_floor_results,
    site_floor_acceptance,
)
from routerinterp.fidelity.path_d import (
    investigate_stock_xllm_fa2_feasibility,
    path_d_independence_checks,
)
from routerinterp.runtime.flash_backend import flash_attention_probe

BASELINE_SHA = "355b9b2eee0f4e90f1311f5d4e29bcd9d7a5a690"
TASK_ID = "ITR-01-R1-A"
DEFAULT_OUT = repo_root() / "execution_records" / "itr01_r1a"
PRIOR_OUT = repo_root() / "execution_records" / "itr01_r1"

# Verified prior artifacts that must be preserved (copied, not overwritten in place).
PRESERVE_F1 = "f1_rmsnorm_validation.json"
PRESERVE_F5 = "f5_arc_normalization.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def preserve_prior_f1_f5(*, out_dir: Path) -> dict[str, Any]:
    """Copy verified F1/F5 evidence; refuse if missing or empty."""
    preserved: dict[str, Any] = {}
    for name in (PRESERVE_F1, PRESERVE_F5):
        src = PRIOR_OUT / name
        if not src.is_file():
            raise FileNotFoundError(f"missing verified prior artifact: {src}")
        dst = out_dir / "preserved" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        # Ensure historical file in itr01_r1 is untouched (compare hashes).
        src_hash = _sha256_file(src)
        dst_hash = _sha256_file(dst)
        if src_hash != dst_hash:
            raise RuntimeError(f"preserve copy hash mismatch for {name}")
        payload = json.loads(src.read_text(encoding="utf-8"))
        preserved[name] = {
            "source": str(src),
            "copy": str(dst),
            "sha256": src_hash,
            "ok_field": payload.get("ok"),
            "historical_path_unchanged": True,
        }
    # Also record SUMMARY pointers without rewriting SUMMARY.json in itr01_r1.
    summary = PRIOR_OUT / "SUMMARY.json"
    preserved["SUMMARY.json"] = {
        "source": str(summary),
        "sha256": _sha256_file(summary) if summary.is_file() else None,
        "overwritten": False,
    }
    return {
        "preserved": preserved,
        "criteria_relaxed": False,
        "historical_results_overwritten": False,
        "ok": all(
            preserved[n].get("ok_field") is True for n in (PRESERVE_F1, PRESERVE_F5)
        ),
    }


def build_readiness_report() -> dict[str, Any]:
    f2f3 = build_differential_study_prepare_report()
    f4 = build_behavioral_carryover_prepare_report()
    stock = investigate_stock_xllm_fa2_feasibility()
    independence = path_d_independence_checks()
    flash = flash_attention_probe()
    sites = enumerate_routing_sites()
    cost = cost_envelope_differential_study(n_prompts=int(f2f3["prompts"]["n"]))

    # Positive / negative gate smoke (CPU; no GPU).
    pos_floor = site_floor_acceptance(
        disagreement_rate=0.0, benign_floor_rate=0.0, n_tokens=10
    )
    neg_floor = site_floor_acceptance(
        disagreement_rate=0.01, benign_floor_rate=0.0, n_tokens=10
    )
    pos_2x = site_floor_acceptance(
        disagreement_rate=0.02, benign_floor_rate=0.01, n_tokens=10
    )
    neg_2x = site_floor_acceptance(
        disagreement_rate=0.03, benign_floor_rate=0.01, n_tokens=10
    )
    floor_demo = aggregate_site_floor_results(
        {"pos_zero": pos_floor, "pos_2x": pos_2x}
    )
    # Separate carryover gates demo (synthetic perfect agreement).
    carry_pos = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=[0, 1, 2],
        hellaswag_preds_b=[0, 1, 2],
        arc_natural_preds_a=[1, 1],
        arc_natural_preds_b=[1, 1],
        arc_frozen_preds_a=[0, 2, 3],
        arc_frozen_preds_b=[0, 2, 3],
    )
    carry_neg = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=[0] * 100,
        hellaswag_preds_b=[0] * 98 + [1, 1],  # 98% < 99%
        arc_natural_preds_a=[1],
        arc_natural_preds_b=[1],
        arc_frozen_preds_a=[2],
        arc_frozen_preds_b=[2],
    )

    return {
        "task_id": TASK_ID,
        "baseline_sha": BASELINE_SHA,
        "paid_execution": False,
        "no_GPU_execution": True,
        "no_automatic_retries": True,
        "no_T006": True,
        "no_threshold_relaxation": True,
        "paths": [
            {
                "path_id": p.path_id,
                "config": {
                    "rmsnorm_affine_gain_mode": path_runtime_config(
                        p
                    ).rmsnorm_affine_gain_mode,
                    "attention_backend": path_runtime_config(p).attention_backend,
                },
                "is_independent_comparator": p.is_independent_comparator,
            }
            for p in PATHS
        ],
        "path_d": {
            "feasibility": stock,
            "independence": independence,
        },
        "path_c_flash": {
            "enforcement": "SDPBackend.FLASH_ATTENTION_only_fail_closed",
            "probe": flash,
            "fa3_forbidden": True,
        },
        "prompts": f2f3["prompts"],
        "floor_criterion": preregistered_floor_criterion(),
        "routing_sites": {
            "expected": EXPECTED_ROUTING_SITES,
            "enumerated": len(sites),
            "ok": len(sites) == EXPECTED_ROUTING_SITES,
        },
        "harness_metrics": harness_metric_manifest(),
        "backend_lock": backend_lock_specification(),
        "behavioral_carryover": f4,
        "carryover_agreement_min": AGREEMENT_MIN,
        "cost_envelope": cost,
        "acceptance_gate_demos": {
            "floor_positive_zero": pos_floor,
            "floor_negative_zero": neg_floor,
            "floor_positive_2x": pos_2x,
            "floor_negative_2x": neg_2x,
            "floor_aggregate_positive": floor_demo,
            "carryover_positive": carry_pos,
            "carryover_negative": carry_neg,
        },
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ok": (
            bool(f2f3.get("ok"))
            and bool(f4.get("ok"))
            and bool(stock.get("ok"))
            and bool(independence.get("ok"))
            and len(sites) == EXPECTED_ROUTING_SITES
            and bool(cost.get("ok"))
            and pos_floor["passed"]
            and not neg_floor["passed"]
            and pos_2x["passed"]
            and not neg_2x["passed"]
            and carry_pos["ok"]
            and not carry_neg["ok"]
        ),
    }


def write_readiness_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    out = out_dir or DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)

    preserve = preserve_prior_f1_f5(out_dir=out)
    report = build_readiness_report()
    report["preserve_f1_f5"] = preserve

    from modal_jobs.differential_runtime import (
        construct_differential_pipeline_locally,
    )

    modal_prep = construct_differential_pipeline_locally()

    (out / "BASELINE_SHA.txt").write_text(BASELINE_SHA + "\n", encoding="utf-8")
    _write_json(out / "READINESS_REPORT.json", report)
    _write_json(out / "path_d_feasibility.json", report["path_d"])
    _write_json(out / "path_c_flash_enforcement.json", report["path_c_flash"])
    _write_json(out / "differential_prompts.json", report["prompts"])
    _write_json(out / "floor_criterion_preregistered.json", report["floor_criterion"])
    _write_json(out / "harness_metrics.json", report["harness_metrics"])
    _write_json(out / "cost_envelope_recalculated.json", report["cost_envelope"])
    _write_json(out / "behavioral_carryover.json", report["behavioral_carryover"])
    _write_json(out / "backend_lock_specification.json", report["backend_lock"])
    _write_json(out / "modal_detached_prepare.json", modal_prep)
    _write_json(
        out / "acceptance_gate_demos.json", report["acceptance_gate_demos"]
    )
    _write_json(
        out / "SUMMARY.json",
        {
            "task_id": TASK_ID,
            "baseline_sha": BASELINE_SHA,
            "paid_execution": False,
            "no_GPU_execution": True,
            "no_T006": True,
            "preserve_f1_f5_ok": preserve["ok"],
            "historical_results_overwritten": False,
            "criteria_relaxed": False,
            "prompts_ok": report["prompts"].get("ok"),
            "includes_256": report["prompts"].get("includes_256"),
            "all_bins_covered": report["prompts"].get("all_bins_covered"),
            "routing_sites": report["routing_sites"],
            "path_d_engine": report["path_d"]["feasibility"]["selected_engine"],
            "cost_within_five": report["cost_envelope"].get(
                "within_five_dollars_without_build"
            ),
            "modal_authorization_status": modal_prep.get("authorization_status"),
            "ok": bool(report["ok"]) and bool(preserve["ok"]),
            "generated_at_utc": report["generated_at_utc"],
        },
    )

    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "ARTIFACT_HASHES.json"
    }
    _write_json(out / "ARTIFACT_HASHES.json", hashes)
    return {
        "out_dir": str(out),
        "summary_ok": bool(report["ok"]) and bool(preserve["ok"]),
        "n_artifacts": len(hashes),
    }


def main() -> None:
    result = write_readiness_artifacts()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
