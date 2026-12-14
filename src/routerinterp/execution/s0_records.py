"""T005-S0 execution record staging and checkpoint success evidence.

Intermediate records stay outside the git working tree (temp/runtime dir)
until an operation concludes, so clean Git provenance can be captured before
ledger consumption. Final records may be promoted into
``execution_records/migration/`` after conclusion.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root

CHECKPOINT_SUCCESS_RECORD = "t005s0_checkpoint_download_success.json"
FINAL_RECORDS_DIR = "execution_records/migration"


def runtime_records_dir() -> Path:
    """Directory for in-flight records (outside the working tree by default)."""
    env = os.environ.get("ROUTERINTERP_S0_RUNTIME_DIR")
    if env:
        path = Path(env)
    else:
        path = Path(tempfile.gettempdir()) / "routerinterp_t005s0_runtime"
    path.mkdir(parents=True, exist_ok=True)
    return path


def final_records_dir() -> Path:
    env = os.environ.get("ROUTERINTERP_S0_FINAL_RECORDS_DIR")
    if env:
        path = Path(env)
    else:
        path = repo_root() / FINAL_RECORDS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_runtime_record(name: str, payload: dict[str, Any]) -> Path:
    """Write an intermediate record outside the working tree."""
    path = runtime_records_dir() / name
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def promote_execution_record(name: str, payload: dict[str, Any]) -> Path:
    """Promote a concluded record into the repository execution_records tree."""
    # Always persist runtime copy first (survives promote failures).
    write_runtime_record(name, payload)
    path = final_records_dir() / name
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def load_json_record(*candidates: Path) -> dict[str, Any] | None:
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return None


def checkpoint_success_candidates() -> tuple[Path, Path]:
    name = CHECKPOINT_SUCCESS_RECORD
    return runtime_records_dir() / name, final_records_dir() / name


def write_checkpoint_success_record(payload: dict[str, Any]) -> Path:
    """Record verified checkpoint acquisition (required before smoke)."""
    body = dict(payload)
    body.setdefault("operation", "checkpoint_download")
    body["manifest_verified"] = bool(body.get("manifest_verified"))
    body["status"] = str(body.get("status") or "")
    if not (
        body.get("manifest_verified") is True
        and body.get("status") in {"verified", "ok"}
        and body.get("manifest_sha256")
    ):
        raise PreflightError(
            "refusing to write checkpoint success record without "
            "status verified/ok, manifest_verified=true, and manifest_sha256"
        )
    # Promote at download conclusion so smoke can find a durable success record.
    return promote_execution_record(CHECKPOINT_SUCCESS_RECORD, body)


def load_checkpoint_success_record() -> dict[str, Any] | None:
    runtime, final = checkpoint_success_candidates()
    # Prefer final promoted evidence; fall back to runtime staging.
    return load_json_record(final, runtime)


def assert_verified_checkpoint_record() -> dict[str, Any]:
    """Require a verified success record — ledger consumption alone is insufficient."""
    record = load_checkpoint_success_record()
    if record is None:
        raise PreflightError(
            "successful checkpoint acquisition record required before L40S smoke "
            f"(missing {CHECKPOINT_SUCCESS_RECORD})"
        )
    if record.get("manifest_verified") is not True:
        raise PreflightError(
            "checkpoint acquisition record present but manifest_verified is not true"
        )
    if record.get("status") not in {"verified", "ok"}:
        raise PreflightError(
            f"checkpoint acquisition record status {record.get('status')!r} "
            "is not verified"
        )
    if not record.get("manifest_sha256"):
        raise PreflightError(
            "checkpoint acquisition record missing manifest_sha256"
        )
    return record
