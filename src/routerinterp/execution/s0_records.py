"""T005-S0 execution record staging and checkpoint success evidence.

Throughout the execution campaign both runtime and final-record directories
remain **outside** the git working tree so clean Git provenance can be
captured before ledger consumption.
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
DOWNLOAD_RUN_ID = "T005-S0-checkpoint-download"
REQUIRED_WORKSPACE_ID = "ronithworks"


def assert_outside_working_tree(path: Path) -> Path:
    """Fail closed if ``path`` resolves inside the repository working tree."""
    root = repo_root().resolve()
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return resolved
    raise PreflightError(
        f"record directory {resolved} is inside the working tree {root}; "
        "campaign records must remain outside the repository"
    )


def runtime_records_dir() -> Path:
    """In-flight records directory (always outside the working tree)."""
    env = os.environ.get("ROUTERINTERP_S0_RUNTIME_DIR")
    if env:
        path = Path(env)
    else:
        path = Path(tempfile.gettempdir()) / "routerinterp_t005s0_runtime"
    path = assert_outside_working_tree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def final_records_dir() -> Path:
    """Concluded-record directory (always outside the working tree)."""
    env = os.environ.get("ROUTERINTERP_S0_FINAL_RECORDS_DIR")
    if env:
        path = Path(env)
    else:
        path = Path(tempfile.gettempdir()) / "routerinterp_t005s0_final"
    path = assert_outside_working_tree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def campaign_record_dirs() -> dict[str, str]:
    runtime = runtime_records_dir()
    final = final_records_dir()
    return {
        "runtime_records_dir": str(runtime),
        "final_records_dir": str(final),
        "outside_working_tree": True,
        "repo_root": str(repo_root().resolve()),
    }


def write_runtime_record(name: str, payload: dict[str, Any]) -> Path:
    """Write an intermediate record outside the working tree."""
    path = runtime_records_dir() / name
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def promote_execution_record(name: str, payload: dict[str, Any]) -> Path:
    """Promote a concluded record to the outside-tree final directory."""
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
    from routerinterp.models.pins import load_huginn_pins

    pins = load_huginn_pins()
    body = dict(payload)
    body.setdefault("operation", "checkpoint_download")
    body["manifest_verified"] = bool(body.get("manifest_verified"))
    body["status"] = str(body.get("status") or "")
    body.setdefault("workspace_id", REQUIRED_WORKSPACE_ID)
    body.setdefault("run_id", DOWNLOAD_RUN_ID)
    if not (
        body.get("manifest_verified") is True
        and body.get("status") in {"verified", "ok"}
        and body.get("manifest_sha256")
    ):
        raise PreflightError(
            "refusing to write checkpoint success record without "
            "status verified/ok, manifest_verified=true, and manifest_sha256"
        )
    if body.get("manifest_sha256") != pins.manifest_sha256:
        raise PreflightError(
            "checkpoint success record manifest_sha256 does not match "
            f"pinned manifest {pins.manifest_sha256}"
        )
    if body.get("workspace_id") != REQUIRED_WORKSPACE_ID:
        raise PreflightError(
            f"checkpoint success record workspace_id {body.get('workspace_id')!r} "
            f"!= required {REQUIRED_WORKSPACE_ID!r}"
        )
    if body.get("run_id") != DOWNLOAD_RUN_ID:
        raise PreflightError(
            f"checkpoint success record run_id {body.get('run_id')!r} "
            f"!= required {DOWNLOAD_RUN_ID!r}"
        )
    return promote_execution_record(CHECKPOINT_SUCCESS_RECORD, body)


def load_checkpoint_success_record() -> dict[str, Any] | None:
    runtime, final = checkpoint_success_candidates()
    return load_json_record(final, runtime)


def assert_verified_checkpoint_record() -> dict[str, Any]:
    """Require a verified success record matching pinned identity fields."""
    from routerinterp.models.pins import load_huginn_pins

    pins = load_huginn_pins()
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
    if record.get("manifest_sha256") != pins.manifest_sha256:
        raise PreflightError(
            "checkpoint acquisition record manifest_sha256 "
            f"{record.get('manifest_sha256')!r} does not match pinned "
            f"{pins.manifest_sha256!r}"
        )
    if record.get("workspace_id") != REQUIRED_WORKSPACE_ID:
        raise PreflightError(
            f"checkpoint acquisition record workspace_id "
            f"{record.get('workspace_id')!r} != {REQUIRED_WORKSPACE_ID!r}"
        )
    if record.get("run_id") != DOWNLOAD_RUN_ID:
        raise PreflightError(
            f"checkpoint acquisition record run_id {record.get('run_id')!r} "
            f"!= {DOWNLOAD_RUN_ID!r}"
        )
    return record
