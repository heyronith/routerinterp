"""Authorization restricted to the IPR-03-R5.2 routing-trace audit."""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import (
    CPU_ANALYSIS_AUTHORIZED,
    GPU_ENGINEERING_AUTHORIZED,
    HARDWARE_BENCHMARK_AUTHORIZED,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
)

TASK_ID = "IPR-03-R5.2"
AUTHORIZED_INVOCATION_ID = "IPR-03-R5_2-routing-trace-audit"
AUTHORIZED_CAMPAIGN_ID = "IPR-03-R5_2-routing-trace-audit"
AUTHORIZED_CEILING_USD = 0.63
# IPR-03-R5.2 execution has ended. Routing-audit authorization is disabled.
ROUTING_AUDIT_AUTHORIZED = False
ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED = False
ROUTING_AUDIT_EXECUTE_ENV = "IPR03_R5_2_ROUTING_AUDIT_EXECUTE"
ROUTING_AUDIT_INVOCATION_ENV = "IPR03_R5_2_ROUTING_AUDIT_INVOCATION"


def routing_audit_permitted(
    invocation_id: str | None = None,
    *,
    require_invocation: bool = True,
) -> bool:
    if not (
        ROUTING_AUDIT_AUTHORIZED
        and ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(ROUTING_AUDIT_EXECUTE_ENV) == "1"
    ):
        return False
    if CPU_ANALYSIS_AUTHORIZED or GPU_ENGINEERING_AUTHORIZED:
        return False
    if HARDWARE_BENCHMARK_AUTHORIZED:
        return False
    if not require_invocation:
        return True
    expected_env = os.environ.get(ROUTING_AUDIT_INVOCATION_ENV)
    if expected_env != AUTHORIZED_INVOCATION_ID:
        return False
    return invocation_id == AUTHORIZED_INVOCATION_ID


def require_routing_audit_authorized(
    invocation_id: str | None = None,
    *,
    require_invocation: bool = True,
) -> None:
    if not routing_audit_permitted(
        invocation_id, require_invocation=require_invocation
    ):
        raise PreflightError(
            "IPR-03-R5.2 routing-trace audit refused: not authorized outside "
            f"invocation {AUTHORIZED_INVOCATION_ID}"
        )


def authorization_record() -> dict[str, Any]:
    return {
        "task": TASK_ID,
        "baseline": "c1bd80a4818fc43f7e07901d2dc5727d8e21a751",
        "scope": "one routing-trace audit",
        "invocation_id": AUTHORIZED_INVOCATION_ID,
        "campaign_id": AUTHORIZED_CAMPAIGN_ID,
        "owner_authorized_expenditure_ceiling_usd": AUTHORIZED_CEILING_USD,
        "resources": {"cpu_cores": 8, "memory_gib": 32},
        "maximum_worker_runtime_seconds": 1800,
        "max_containers": 1,
        "launches": 1,
        "automatic_retries": 0,
        "authorization_flags": {
            "ROUTING_AUDIT_AUTHORIZED": ROUTING_AUDIT_AUTHORIZED,
            "ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED": (
                ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED
            ),
            "PAID_EXECUTION_AUTHORIZED": PAID_EXECUTION_AUTHORIZED,
            "CPU_ANALYSIS_AUTHORIZED": CPU_ANALYSIS_AUTHORIZED,
            "GPU_ENGINEERING_AUTHORIZED": GPU_ENGINEERING_AUTHORIZED,
            "HARDWARE_BENCHMARK_AUTHORIZED": HARDWARE_BENCHMARK_AUTHORIZED,
        },
        "cpu_production": "prohibited",
        "reextraction": "not_authorized",
        "calibration": "not_authorized",
        "gpu_engineering": "not_authorized",
        "t013": "not_authorized",
        "sealed_test_access": "not_authorized",
        "read_existing_traces_without_modification": True,
        "disable_authorization_after_execution": True,
    }
