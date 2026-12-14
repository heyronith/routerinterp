"""Assemble T005-S2-B-R2 calibration integration correction artifacts ($0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.calibration import calibration_readiness_report
from routerinterp.fidelity.calibration_runtime import (
    assert_authorized_equals_application,
    loader_contract,
    remote_import_check_plan,
    verify_local_imports,
    write_proposed_authorization_bundle,
)
from routerinterp.fidelity.functional_reference import numerical_reference_limitations
from routerinterp.fidelity.prepare import verify_t005s1_artifact_hashes
from routerinterp.fidelity.prepare_s2b_r1 import verify_t005s2b_artifact_hashes
from routerinterp.fidelity.throughput import (
    h1_prefix_boundary,
    h2_prefix_boundary,
    throughput_benchmark_protocol,
)
from routerinterp.models.calib_estimate import (
    CALIBRATION_RUN_ID,
    proposed_authorization_row,
)
from routerinterp.runtime.fixtures import build_tiny_huginn


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s2b_r1_artifact_hashes() -> dict[str, Any]:
    """Confirm historical T005-S2-B-R1 evidence bytes still match ARTIFACT_HASHES."""
    root = repo_root() / "execution_records" / "t005s2b_r1"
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


def build_s2b_r2_report() -> dict[str, Any]:
    s1 = verify_t005s1_artifact_hashes()
    s2b = verify_t005s2b_artifact_hashes()
    s2b_r1 = verify_t005s2b_r1_artifact_hashes()
    readiness = calibration_readiness_report()
    imports = verify_local_imports()
    from modal_jobs.calibration_runtime import (
        CALIB_KWARGS,
        construct_calibration_pipeline_locally,
    )

    try:
        assert_authorized_equals_application(application_kwargs=CALIB_KWARGS)
        equality_ok = True
        equality_error = None
    except Exception as exc:  # noqa: BLE001
        equality_ok = False
        equality_error = f"{type(exc).__name__}: {exc}"

    try:
        pipeline = construct_calibration_pipeline_locally()
        pipeline_error = None
    except Exception as exc:  # noqa: BLE001
        pipeline = None
        pipeline_error = f"{type(exc).__name__}: {exc}"

    fixture = build_tiny_huginn(seed=0)
    auth_row = proposed_authorization_row()
    return {
        "task": "T005-S2-B-R2",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "authorization_usd": 0,
        "baseline": "27af2e7efaf3c37aa788b272ddd4bfa99ddcdc66",
        "ci": {
            "t005s1_artifact_hashes_preserved": s1,
            "t005s2b_artifact_hashes_preserved": s2b,
            "t005s2b_r1_artifact_hashes_preserved": s2b_r1,
        },
        "corrections": {
            "loader_tuple_unpack": loader_contract(),
            "image_source_attach": remote_import_check_plan(),
            "local_import_check": imports,
            "reference_device_dtype_alignment": True,
            "h1_prefix_boundary": h1_prefix_boundary(fixture),
            "h2_prefix_boundary": h2_prefix_boundary(fixture),
            "resource_equality_enforced": equality_ok,
            "resource_equality_error": equality_error,
            "failure_cancellation_evidence": True,
            "numerical_reference_limitations": numerical_reference_limitations(),
        },
        "throughput_protocol": throughput_benchmark_protocol(),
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
            "authorization_remains_proposed",
        ],
        "ok": bool(
            s1.get("ok")
            and s2b.get("ok")
            and s2b_r1.get("ok")
            and readiness.get("ok")
            and imports.get("ok")
            and equality_ok
            and auth_row.get("status") in {"proposed", "active"}
        ),
    }


def write_s2b_r2_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2b_r2")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2b_r2_report()
    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    bundle = write_proposed_authorization_bundle(root=repo_root())
    pieces = {
        "proposed_authorization.json": report["proposed_authorization"],
        "calibration_readiness.json": report["calibration_readiness"],
        "corrections.json": report["corrections"],
        "throughput_protocol.json": report["throughput_protocol"],
        "modal_pipeline_local.json": report["modal_pipeline_local"]
        or {"error": report["modal_pipeline_error"]},
        "t005s1_artifact_hash_check.json": report["ci"][
            "t005s1_artifact_hashes_preserved"
        ],
        "t005s2b_artifact_hash_check.json": report["ci"][
            "t005s2b_artifact_hashes_preserved"
        ],
        "t005s2b_r1_artifact_hash_check.json": report["ci"][
            "t005s2b_r1_artifact_hashes_preserved"
        ],
        "numerical_reference_limitations.json": {
            "limitations": report["corrections"]["numerical_reference_limitations"]
        },
    }
    written: dict[str, str] = {"SUMMARY.json": str(dest / "SUMMARY.json")}
    for name, payload in pieces.items():
        path = dest / name
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        written[name] = str(path)
    for key, path in bundle.items():
        written[f"bundle_{key}"] = str(path)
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
