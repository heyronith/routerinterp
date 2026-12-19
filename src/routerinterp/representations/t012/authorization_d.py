"""Authorization gates for T012-D Modal CPU analysis / calibration."""

from __future__ import annotations

import hashlib
import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t012.spec_d import (
    AUTH_PROPAGATION_ENV,
    CALIBRATION_AUTHORIZED,
    CALIBRATION_EXECUTE_ENV,
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
)


def cpu_analysis_permitted() -> bool:
    return (
        bool(CPU_ANALYSIS_AUTHORIZED)
        and bool(PAID_EXECUTION_AUTHORIZED)
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(CPU_ANALYSIS_EXECUTE_ENV) == "1"
    )


def calibration_permitted() -> bool:
    return (
        bool(CALIBRATION_AUTHORIZED)
        and bool(PAID_EXECUTION_AUTHORIZED)
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(CALIBRATION_EXECUTE_ENV) == "1"
    )


def mint_auth_token(*, git_commit_sha: str, run_id: str) -> str:
    material = f"{TASK_ID}|{git_commit_sha}|{run_id}|authorized"
    return hashlib.sha256(material.encode()).hexdigest()


def build_auth_payload(
    *,
    git_commit_sha: str,
    run_id: str,
    calibration: bool = False,
) -> dict[str, Any]:
    token = mint_auth_token(git_commit_sha=git_commit_sha, run_id=run_id)
    return {
        "task_id": TASK_ID,
        "run_id": run_id,
        "git_commit_sha": git_commit_sha,
        "paid_execution_authorized": bool(PAID_EXECUTION_AUTHORIZED),
        "cpu_analysis": not calibration,
        "calibration": bool(calibration),
        "auth_token": token,
        "auth_propagation_env": AUTH_PROPAGATION_ENV,
    }


def verify_worker_authorization(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload.get("paid_execution_authorized"):
        raise PreflightError("worker refused: paid_execution_authorized is false")
    calibration = bool(payload.get("calibration"))
    if calibration:
        if not CALIBRATION_AUTHORIZED:
            raise PreflightError("worker refused: CALIBRATION_AUTHORIZED is False")
    elif not CPU_ANALYSIS_AUTHORIZED:
        raise PreflightError("worker refused: CPU_ANALYSIS_AUTHORIZED is False")
    sha = str(payload.get("git_commit_sha") or "")
    run_id = str(payload.get("run_id") or "")
    if not sha or not run_id:
        raise PreflightError("missing git_commit_sha or run_id")
    expected = mint_auth_token(git_commit_sha=sha, run_id=run_id)
    if str(payload.get("auth_token") or "") != expected:
        raise PreflightError("worker authorization token mismatch")
    os.environ[AUTH_PROPAGATION_ENV] = expected
    os.environ[PAID_EXECUTE_ENV] = "1"
    if calibration:
        os.environ[CALIBRATION_EXECUTE_ENV] = "1"
        if not calibration_permitted():
            raise PreflightError("calibration env propagation failed")
    else:
        os.environ[CPU_ANALYSIS_EXECUTE_ENV] = "1"
        if not cpu_analysis_permitted():
            raise PreflightError("cpu analysis env propagation failed")
    return {
        "ok": True,
        "task_id": TASK_ID,
        "run_id": run_id,
        "git_commit_sha": sha,
        "calibration": calibration,
        "auth_token_verified": True,
    }
