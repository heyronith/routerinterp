"""Assemble T005-S2-D behavioral fidelity pilot preparation artifacts ($0)."""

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
from routerinterp.fidelity.prepare_s2b_r1 import verify_t005s2b_artifact_hashes
from routerinterp.fidelity.prepare_s2b_r2 import verify_t005s2b_r1_artifact_hashes
from routerinterp.models.pilot_estimate import proposed_pilot_authorization_row


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s2c_artifact_hashes() -> dict[str, Any]:
    root = repo_root() / "execution_records" / "t005s2c"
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
    }


def build_s2d_report() -> dict[str, Any]:
    s1 = verify_t005s1_artifact_hashes()
    s2b = verify_t005s2b_artifact_hashes()
    s2b_r1 = verify_t005s2b_r1_artifact_hashes()
    s2c = verify_t005s2c_artifact_hashes()
    # Historical S2-D prepare evidence: pin-only (no Hub acquire). R1 acquires.
    readiness = behavioral_pilot_readiness_report(acquire_datasets=False)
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
        "task": "T005-S2-D",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "authorization_usd": 0,
        "baseline": "f1007fad534ef1e7bc505b99a3ba37f71ed1482d",
        "ci": {
            "t005s1_artifact_hashes_preserved": s1,
            "t005s2b_artifact_hashes_preserved": s2b,
            "t005s2b_r1_artifact_hashes_preserved": s2b_r1,
            "t005s2c_artifact_hashes_preserved": s2c,
        },
        "proposed_authorization": auth,
        "readiness": readiness,
        "monitor_deadlines": limits,
        "modal_pipeline_local": pipeline,
        "modal_pipeline_error": pipeline_error,
        "prohibitions": [
            "no_paid_execution",
            "no_full_benchmark_sweeps",
            "no_checkpoint_redownload",
            "no_T006",
            "authorization_remains_proposed",
        ],
        "ok": bool(
            s1.get("ok")
            and s2b.get("ok")
            and s2b_r1.get("ok")
            and s2c.get("ok")
            and readiness.get("ok")
            and auth.get("status") == "proposed"
            and (
                pipeline is None
                or (
                    pipeline.get("status") == "proposed"
                    and pipeline.get("monitor_deadlines", {}).get(
                        "aligned_with_aggregate_watchdog"
                    )
                )
            )
        ),
    }


def write_s2d_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2d")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2d_report()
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
        "t005s1_artifact_hash_check.json": report["ci"][
            "t005s1_artifact_hashes_preserved"
        ],
        "t005s2c_artifact_hash_check.json": report["ci"][
            "t005s2c_artifact_hashes_preserved"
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
