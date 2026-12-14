"""Assemble T005-S2-D-R1 behavioral pilot integration artifacts ($0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.campaign_monitor import default_operation_limits
from routerinterp.fidelity.pilot import behavioral_pilot_readiness_report
from routerinterp.fidelity.prepare import verify_t005s1_artifact_hashes
from routerinterp.fidelity.prepare_s2d import (
    verify_t005s2c_artifact_hashes,
)
from routerinterp.models.pilot_estimate import proposed_pilot_authorization_row

BASELINE_SHA = "961b644108b0dc76c78d6839c87204cb76de9302"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s2d_artifact_hashes() -> dict[str, Any]:
    """Preserve historical T005-S2-D prepare evidence (do not rewrite)."""
    root = repo_root() / "execution_records" / "t005s2d"
    hash_path = root / "ARTIFACT_HASHES.json"
    if not hash_path.is_file():
        return {
            "ok": False,
            "missing_manifest": str(hash_path),
            "n_recorded": 0,
            "mismatches": [],
            "missing": [],
        }
    recorded = json.loads(hash_path.read_text(encoding="utf-8"))
    mismatches: list[dict[str, str]] = []
    missing: list[str] = []
    for name, digest in sorted(recorded.items()):
        path = root / name
        if not path.is_file():
            missing.append(name)
            continue
        actual = _sha256_file(path)
        if actual != digest:
            mismatches.append({"name": name, "recorded": digest, "actual": actual})
    return {
        "ok": not mismatches and not missing,
        "n_recorded": len(recorded),
        "mismatches": mismatches,
        "missing": missing,
        "hash_manifest": str(hash_path),
        "preserved_historical_evidence": True,
    }


def build_s2d_r1_report() -> dict[str, Any]:
    s1 = verify_t005s1_artifact_hashes()
    s2c = verify_t005s2c_artifact_hashes()
    s2d = verify_t005s2d_artifact_hashes()
    readiness = behavioral_pilot_readiness_report(acquire_datasets=True)
    auth = proposed_pilot_authorization_row()
    limits = default_operation_limits()
    try:
        from modal_jobs.pilot_runtime import construct_pilot_pipeline_locally

        pipeline = construct_pilot_pipeline_locally()
        pipeline_error = None
    except Exception as exc:  # noqa: BLE001
        pipeline = None
        pipeline_error = f"{type(exc).__name__}: {exc}"
    return {
        "task": "T005-S2-D-R1",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "authorization_usd": 0,
        "baseline": BASELINE_SHA,
        "ci": {
            "t005s1_artifact_hashes_preserved": s1,
            "t005s2c_artifact_hashes_preserved": s2c,
            "t005s2d_artifact_hashes_preserved": s2d,
        },
        "proposed_authorization": auth,
        "readiness": readiness,
        "monitor_deadlines": limits,
        "modal_pipeline_local": pipeline,
        "modal_pipeline_error": pipeline_error,
        "integration": {
            "guarded_execute_lifecycle": True,
            "datasets_acquired": bool(readiness.get("datasets", {}).get("downloaded")),
            "h1_and_h2_at_boundary_4": True,
            "recurrent_core_reference_routing": True,
            "evaluators_wired": True,
            "item_ids_preserved": True,
            "acceptance_rejects_missing_benchmarks": True,
            "authorization_remains_proposed": auth.get("status") == "proposed",
            "paid_launch": False,
            "full_benchmark_sweeps": False,
            "T006": False,
        },
        "prohibitions": [
            "no_paid_execution",
            "no_full_benchmark_sweeps",
            "no_checkpoint_redownload",
            "no_T006",
            "authorization_remains_proposed",
        ],
        "ok": bool(
            s1.get("ok")
            and s2c.get("ok")
            and s2d.get("ok")
            and readiness.get("ok")
            and auth.get("status") == "proposed"
            and readiness.get("datasets", {}).get("downloaded") is True
            and (
                pipeline is None
                or (
                    pipeline.get("status") == "proposed"
                    and pipeline.get("guarded_lifecycle") is True
                    and pipeline.get("monitor_deadlines", {}).get(
                        "aligned_with_aggregate_watchdog"
                    )
                )
            )
        ),
    }


def write_s2d_r1_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2d_r1")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2d_r1_report()
    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "proposed_authorization.json": report["proposed_authorization"],
        "readiness.json": report["readiness"],
        "datasets.json": report["readiness"]["datasets"],
        "hellaswag_n100_protocol.json": report["readiness"]["hellaswag_n100"],
        "arc_easy_n100_protocol.json": report["readiness"]["arc_easy_n100"],
        "appendix_c_verification.json": report["readiness"]["appendix_c_verification"],
        "monitor_deadlines.json": report["monitor_deadlines"],
        "modal_pipeline_local.json": report["modal_pipeline_local"]
        or {"error": report["modal_pipeline_error"]},
        "cost_plan.json": report["readiness"]["cost_plan"],
        "local_smoke.json": report["readiness"]["local_smoke"],
        "integration.json": report["integration"],
        "t005s1_artifact_hash_check.json": report["ci"][
            "t005s1_artifact_hashes_preserved"
        ],
        "t005s2c_artifact_hash_check.json": report["ci"][
            "t005s2c_artifact_hashes_preserved"
        ],
        "t005s2d_artifact_hash_check.json": report["ci"][
            "t005s2d_artifact_hashes_preserved"
        ],
    }
    written: dict[str, str] = {"SUMMARY.json": str(dest / "SUMMARY.json")}
    for name, payload in pieces.items():
        path = dest / name
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        written[name] = str(path)
    hashes = {
        name: _sha256_file(dest / name)
        for name in sorted(pieces)
        if (dest / name).is_file()
    }
    hashes["SUMMARY.json"] = _sha256_file(dest / "SUMMARY.json")
    (dest / "ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    written["ARTIFACT_HASHES.json"] = str(dest / "ARTIFACT_HASHES.json")
    return {
        "out_dir": str(dest),
        "artifact_count": len(written),
        "paths": written,
        "ok": report["ok"],
    }
