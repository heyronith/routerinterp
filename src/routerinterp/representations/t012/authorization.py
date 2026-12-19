"""Authorization gates for T012-B paid Modal extract/analyze."""

from __future__ import annotations

import hashlib
import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t012.spec import (
    AUTH_PROPAGATION_ENV,
    CPU_ANALYSIS_EXECUTE_ENV,
    CPU_ROUTING_ANALYSIS_AUTHORIZED,
    GPU_ROUTING_EXTRACTION_AUTHORIZED,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
    TASK_ID,
)


def paid_gpu_extraction_permitted() -> bool:
    return (
        bool(PAID_EXECUTION_AUTHORIZED)
        and bool(GPU_ROUTING_EXTRACTION_AUTHORIZED)
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
    )


def cpu_analysis_execution_permitted() -> bool:
    return bool(CPU_ROUTING_ANALYSIS_AUTHORIZED) and (
        os.environ.get(CPU_ANALYSIS_EXECUTE_ENV) == "1"
    )


def mint_auth_token(*, git_commit_sha: str, run_id: str) -> str:
    material = f"{TASK_ID}|{git_commit_sha}|{run_id}|authorized"
    return hashlib.sha256(material.encode()).hexdigest()


def build_auth_payload(
    *,
    git_commit_sha: str,
    run_id: str,
    paid_execution_authorized: bool,
    cpu_analysis: bool = False,
) -> dict[str, Any]:
    token = mint_auth_token(git_commit_sha=git_commit_sha, run_id=run_id)
    return {
        "task_id": TASK_ID,
        "run_id": run_id,
        "git_commit_sha": git_commit_sha,
        "paid_execution_authorized": bool(paid_execution_authorized),
        "cpu_analysis": bool(cpu_analysis),
        "auth_token": token,
        "gpu_extraction_authorized_flag": bool(GPU_ROUTING_EXTRACTION_AUTHORIZED),
        "cpu_analysis_authorized_flag": bool(CPU_ROUTING_ANALYSIS_AUTHORIZED),
        "paid_execute_env": PAID_EXECUTE_ENV,
        "cpu_analysis_execute_env": CPU_ANALYSIS_EXECUTE_ENV,
    }


def propagate_auth_environment(auth_token: str) -> None:
    os.environ[AUTH_PROPAGATION_ENV] = auth_token
    os.environ[PAID_EXECUTE_ENV] = "1"


def verify_worker_authorization(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise PreflightError("authorization payload missing")
    if not payload.get("paid_execution_authorized"):
        raise PreflightError("worker refused: paid_execution_authorized is false")
    cpu_analysis = bool(payload.get("cpu_analysis"))
    if cpu_analysis:
        if not CPU_ROUTING_ANALYSIS_AUTHORIZED:
            raise PreflightError(
                "worker refused: local CPU_ROUTING_ANALYSIS_AUTHORIZED is False"
            )
    elif not paid_gpu_extraction_permitted():
        raise PreflightError(
            "worker refused: local GPU/PAID extraction gates not active"
        )
    git_commit_sha = str(payload.get("git_commit_sha") or "")
    run_id = str(payload.get("run_id") or "")
    if not git_commit_sha or not run_id:
        raise PreflightError("worker authorization missing git_commit_sha or run_id")
    expected = mint_auth_token(git_commit_sha=git_commit_sha, run_id=run_id)
    observed = str(payload.get("auth_token") or "")
    if observed != expected:
        raise PreflightError("worker authorization token mismatch")
    env_token = os.environ.get(AUTH_PROPAGATION_ENV)
    if env_token is not None and env_token != "" and env_token != expected:
        raise PreflightError(
            f"worker {AUTH_PROPAGATION_ENV} does not match launcher token"
        )
    if cpu_analysis:
        os.environ[AUTH_PROPAGATION_ENV] = expected
        os.environ[CPU_ANALYSIS_EXECUTE_ENV] = "1"
        if not cpu_analysis_execution_permitted():
            raise PreflightError(
                "worker refused: CPU analysis execute env propagation failed"
            )
    else:
        propagate_auth_environment(expected)
    return {
        "ok": True,
        "task_id": TASK_ID,
        "run_id": run_id,
        "git_commit_sha": git_commit_sha,
        "auth_token_verified": True,
        "cpu_analysis": cpu_analysis,
        "auth_env_propagated": True,
    }
