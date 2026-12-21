"""Authorization restricted to the first IPR-03-R5.4 production invocation."""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import (
    GPU_ENGINEERING_AUTHORIZED,
    HARDWARE_BENCHMARK_AUTHORIZED,
    PAID_EXECUTE_ENV,
)

TASK_ID = "IPR-03-R5.4"
AUTHORIZED_CAMPAIGN_ID = "IPR-03-R5_3-production"
AUTHORIZED_INVOCATION_ID = "IPR-03-R5_3-production-1"
AUTHORIZED_CHUNK_ID = "chunk_0000"
AUTHORIZED_RESERVATION_USD = 1.266048
AUTHORIZED_SELECTED_ITERATION = 0

# Enabled only for the first IPR-03-R5.4 production invocation, chunk_0000.
# Pre-launch correction CI succeeded at 09f5d08312f4ac9b8a3697ee830b6f140ebf0924.
# Disabled after the first production invocation executed at
# 7c106a3ded7f9139695082fa11e8bedf85e1c280.
FIRST_PRODUCTION_CHUNK_AUTHORIZED = False
FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED = False
PRODUCTION_EXECUTE_ENV = "IPR03_R5_4_PRODUCTION_EXECUTE"
PRODUCTION_INVOCATION_ENV = "IPR03_R5_4_PRODUCTION_INVOCATION"


def first_production_chunk_permitted(
    *,
    invocation_id: str | None,
    campaign_id: str | None,
    assigned_chunk: str | None,
    resume: bool = False,
    selected_iteration: int | None = None,
) -> bool:
    if not (
        FIRST_PRODUCTION_CHUNK_AUTHORIZED
        and FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(PRODUCTION_EXECUTE_ENV) == "1"
    ):
        return False
    if GPU_ENGINEERING_AUTHORIZED or HARDWARE_BENCHMARK_AUTHORIZED:
        return False
    if os.environ.get(PRODUCTION_INVOCATION_ENV) != AUTHORIZED_INVOCATION_ID:
        return False
    if invocation_id != AUTHORIZED_INVOCATION_ID:
        return False
    if campaign_id != AUTHORIZED_CAMPAIGN_ID:
        return False
    if assigned_chunk != AUTHORIZED_CHUNK_ID:
        return False
    if resume:
        return False
    if (
        selected_iteration is None
        or int(selected_iteration) != AUTHORIZED_SELECTED_ITERATION
    ):
        return False
    return True


def require_first_production_chunk_authorized(payload: dict[str, Any]) -> None:
    if not first_production_chunk_permitted(
        invocation_id=payload.get("invocation_id"),
        campaign_id=payload.get("campaign_id"),
        assigned_chunk=payload.get("assigned_chunk"),
        resume=bool(payload.get("resume_authorized")),
        selected_iteration=payload.get("selected_iteration"),
    ):
        raise PreflightError(
            "IPR-03-R5.4 production analysis refused: authorization is limited "
            f"to invocation {AUTHORIZED_INVOCATION_ID}, campaign "
            f"{AUTHORIZED_CAMPAIGN_ID}, and chunk {AUTHORIZED_CHUNK_ID}"
        )


def authorization_record() -> dict[str, Any]:
    return {
        "task": TASK_ID,
        "baseline": "c68a4e1336c197ad16d7f7f503eb0b7a57b86897",
        "scope": "first production-analysis chunk only",
        "stage": "cpu_statistical_analysis",
        "campaign_id": AUTHORIZED_CAMPAIGN_ID,
        "invocation_id": AUTHORIZED_INVOCATION_ID,
        "assigned_chunk": AUTHORIZED_CHUNK_ID,
        "selected_iteration": AUTHORIZED_SELECTED_ITERATION,
        "owner_authorized_reservation_usd": AUTHORIZED_RESERVATION_USD,
        "n_bootstrap": 2000,
        "n_permutations": 200,
        "max_containers": 1,
        "automatic_retries": 0,
        "detached": True,
        "authorization_flags": {
            "FIRST_PRODUCTION_CHUNK_AUTHORIZED": FIRST_PRODUCTION_CHUNK_AUTHORIZED,
            "FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED": (
                FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED
            ),
            "GPU_ENGINEERING_AUTHORIZED": GPU_ENGINEERING_AUTHORIZED,
            "HARDWARE_BENCHMARK_AUTHORIZED": HARDWARE_BENCHMARK_AUTHORIZED,
        },
        "standalone_calibration": "cancelled",
        "subsequent_production_chunks": "not_authorized",
        "gpu_execution": "not_authorized",
        "t013": "not_authorized",
        "sealed_test_access": "not_authorized",
        "disable_authorization_after_execution": True,
    }
