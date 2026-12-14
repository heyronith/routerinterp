"""Assemble T005-S2-B-R1 calibration readiness artifacts (local; $0)."""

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
)
from routerinterp.fidelity.calibration import calibration_readiness_report
from routerinterp.fidelity.prepare import verify_t005s1_artifact_hashes
from routerinterp.models.calib_estimate import (
    CALIBRATION_RUN_ID,
    proposed_authorization_row,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s2b_artifact_hashes() -> dict[str, Any]:
    """Confirm historical T005-S2-B evidence bytes still match ARTIFACT_HASHES."""
    root = repo_root() / "execution_records" / "t005s2b"
    hash_path = root / "ARTIFACT_HASHES.json"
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


def build_s2b_r1_report() -> dict[str, Any]:
    s1 = verify_t005s1_artifact_hashes()
    s2b = verify_t005s2b_artifact_hashes()
    readiness = calibration_readiness_report()
    from modal_jobs.calibration_runtime import construct_calibration_pipeline_locally

    try:
        pipeline = construct_calibration_pipeline_locally()
        pipeline_error = None
    except Exception as exc:  # noqa: BLE001 — record construct failure without spend
        pipeline = None
        pipeline_error = f"{type(exc).__name__}: {exc}"
    auth_row = proposed_authorization_row()
    return {
        "task": "T005-S2-B-R1",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "authorization_usd": 0,
        "baseline": "8b4be1bef3004c47378275366dea480b99a58be8",
        "ci": {
            "t005s1_artifact_hashes_preserved": s1,
            "t005s2b_artifact_hashes_preserved": s2b,
        },
        "monitor": {
            "diagnosis": diagnose_t005s1_monitor(),
            "limits": default_operation_limits(),
            "deadline_triggers_modal_cancel": True,
            "terminal_state_verification": True,
        },
        "proposed_authorization": auth_row,
        "proposed_run_id": CALIBRATION_RUN_ID,
        "calibration_readiness": readiness,
        "modal_pipeline_local": pipeline,
        "modal_pipeline_error": pipeline_error,
        "prohibitions": [
            "no_paid_execution",
            "no_benchmark_sweeps",
            "no_checkpoint_redownload",
            "no_T006",
        ],
        "ok": bool(
            s1.get("ok")
            and s2b.get("ok")
            and readiness.get("ok")
            and auth_row.get("status") in {"proposed", "active"}
        ),
    }


def write_s2b_r1_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2b_r1")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2b_r1_report()
    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "proposed_authorization.json": report["proposed_authorization"],
        "calibration_readiness.json": report["calibration_readiness"],
        "monitor_capabilities.json": report["monitor"],
        "modal_pipeline_local.json": report["modal_pipeline_local"]
        or {"error": report["modal_pipeline_error"]},
        "t005s1_artifact_hash_check.json": report["ci"][
            "t005s1_artifact_hashes_preserved"
        ],
        "t005s2b_artifact_hash_check.json": report["ci"][
            "t005s2b_artifact_hashes_preserved"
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
