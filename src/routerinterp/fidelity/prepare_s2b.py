"""Assemble T005-S2-B executable fidelity artifacts (local; $0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.campaign_monitor import (
    default_operation_limits,
    diagnose_t005s1_monitor,
    verify_cancellation,
)
from routerinterp.fidelity.frozen_expert import frozen_expert_arc_easy_protocol
from routerinterp.fidelity.hellaswag import hellaswag_native_protocol
from routerinterp.fidelity.l40s_plan import (
    calibration_only_l40s_plan,
    staged_l40s_fidelity_plan,
)
from routerinterp.fidelity.prepare import verify_t005s1_artifact_hashes
from routerinterp.fidelity.targets import locked_behavioral_targets
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.throughput import (
    measure_throughput_matrix,
    throughput_benchmark_protocol,
)
from routerinterp.fidelity.xllm_reference import independent_xllm_reference_path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_s2b_report(*, run_local_throughput: bool = True) -> dict[str, Any]:
    """Build the S2-B executable-fidelity report without paid execution."""
    hash_check = verify_t005s1_artifact_hashes()
    monitor = diagnose_t005s1_monitor()
    cancel_demo = verify_cancellation(
        app_id="ap-synthetic-deadline",
        operation="throughput_calibration",
        lookup=lambda app_id: {
            "status": "cancelled",
            "app_id": app_id,
            "source": "synthetic_unit_verification",
        },
    )
    ref = independent_xllm_reference_path()
    thr_proto = throughput_benchmark_protocol()
    thr_local = (
        measure_throughput_matrix(
            sequence_lengths=(32,),
            repeats=1,
            warmup=0,
            seed=0,
            device="cpu",
        )
        if run_local_throughput
        else {"executed": False, "skipped": True}
    )
    calib = calibration_only_l40s_plan()
    plan = staged_l40s_fidelity_plan()
    report = {
        "task": "T005-S2-B",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "authorization_usd": 0,
        "baseline": "c858528d2b3c1f7a1816d15409585f67cb7994e5",
        "ci": {
            "t005s1_artifact_hashes_preserved": hash_check,
        },
        "monitor": {
            "diagnosis": monitor,
            "limits": default_operation_limits(),
            "cancellation_verification_example": cancel_demo,
            "heartbeat_supported": True,
            "deadline_enforcement_supported": True,
        },
        "locked_targets": locked_behavioral_targets(),
        "hellaswag": hellaswag_native_protocol(),
        "frozen_expert_arc_easy": frozen_expert_arc_easy_protocol(),
        "independent_xllm_reference": ref,
        "throughput_protocol": thr_proto,
        "throughput_local_smoke": thr_local,
        "thresholds": fidelity_acceptance_thresholds(),
        "calibration_only_l40s_plan": calib,
        "staged_l40s_plan": plan,
        "prohibitions": [
            "no_paid_execution",
            "no_custom_cuda",
            "no_new_checkpoint_download",
            "no_sealed_test_access",
            "no_T006",
        ],
        "ok": bool(
            hash_check.get("ok")
            and ref.get("ok")
            and calib.get("within_ceiling")
            and locked_behavioral_targets()["locked"]
        ),
    }
    return report


def write_s2b_artifacts(
    *,
    out_dir: Path | None = None,
    run_local_throughput: bool = True,
) -> dict[str, Any]:
    """Write S2-B artifacts under execution_records/t005s2b/."""
    dest = out_dir or (repo_root() / "execution_records" / "t005s2b")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2b_report(run_local_throughput=run_local_throughput)
    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "locked_targets.json": report["locked_targets"],
        "hellaswag_protocol.json": report["hellaswag"],
        "frozen_expert_arc_easy.json": report["frozen_expert_arc_easy"],
        "xllm_reference_path.json": report["independent_xllm_reference"],
        "throughput_protocol.json": report["throughput_protocol"],
        "throughput_local_smoke.json": report["throughput_local_smoke"],
        "fidelity_thresholds.json": report["thresholds"],
        "calibration_only_l40s_plan.json": report["calibration_only_l40s_plan"],
        "staged_l40s_plan.json": report["staged_l40s_plan"],
        "monitor_capabilities.json": report["monitor"],
        "t005s1_artifact_hash_check.json": report["ci"][
            "t005s1_artifact_hashes_preserved"
        ],
    }
    for name, payload in pieces.items():
        (dest / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(dest.iterdir())
        if p.is_file() and p.name != "ARTIFACT_HASHES.json"
    }
    (dest / "ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report["artifacts_dir"] = str(dest)
    report["artifact_count"] = len(hashes)
    return report
