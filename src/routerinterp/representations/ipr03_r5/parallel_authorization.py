"""Authorization for the IPR-03-R5.5 parallel CPU production campaign."""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import (
    GPU_ENGINEERING_AUTHORIZED,
    HARDWARE_BENCHMARK_AUTHORIZED,
    PAID_EXECUTE_ENV,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_CEILING_USD,
    CAMPAIGN_ID,
    INVOCATION_ID,
    N_BOOTSTRAP,
    N_PERMUTATIONS,
    N_WORKERS,
    SELECTED_ITERATION,
)

TASK_ID = "IPR-03-R5.6"

# The owner authorized the remaining $14.99957818 expenditure for IPR-03-R5.6
# on 2026-12-21. Disabled after invocation IPR-03-R5_6-production-1 ended
# following an unexpected orchestrator failure. A further invocation requires
# new authorization.
PARALLEL_CAMPAIGN_AUTHORIZED = False
PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED = False
OWNER_LAUNCH_AUTHORIZATION_RECORDED = True
CAMPAIGN_EXECUTE_ENV = "IPR03_R5_6_CAMPAIGN_EXECUTE"
CAMPAIGN_INVOCATION_ENV = "IPR03_R5_6_CAMPAIGN_INVOCATION"


def parallel_campaign_permitted(
    *,
    campaign_id: str | None,
    invocation_id: str | None,
) -> bool:
    if not (
        PARALLEL_CAMPAIGN_AUTHORIZED
        and PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED
        and OWNER_LAUNCH_AUTHORIZATION_RECORDED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(CAMPAIGN_EXECUTE_ENV) == "1"
        and os.environ.get(CAMPAIGN_INVOCATION_ENV) == INVOCATION_ID
    ):
        return False
    if GPU_ENGINEERING_AUTHORIZED or HARDWARE_BENCHMARK_AUTHORIZED:
        return False
    return campaign_id == CAMPAIGN_ID and invocation_id == INVOCATION_ID


def require_parallel_campaign_authorized(payload: dict[str, Any]) -> None:
    if not parallel_campaign_permitted(
        campaign_id=payload.get("campaign_id"),
        invocation_id=payload.get("invocation_id"),
    ):
        raise PreflightError(
            "IPR-03-R5.6 parallel production recovery refused: authorization is "
            f"limited to campaign {CAMPAIGN_ID} and invocation {INVOCATION_ID}"
        )
    if int(payload.get("n_bootstrap", N_BOOTSTRAP)) != N_BOOTSTRAP:
        raise PreflightError("parallel campaign requires 2,000 bootstrap replicates")
    if int(payload.get("n_permutations", N_PERMUTATIONS)) != N_PERMUTATIONS:
        raise PreflightError("parallel campaign requires 200 permutations")
    if int(payload.get("selected_iteration", SELECTED_ITERATION)) != SELECTED_ITERATION:
        raise PreflightError("parallel campaign selected iteration is fixed at 0")
    from routerinterp.representations.ipr03_r4.spec import (
        CPU_ANALYSIS_AUTHORIZED,
        PAID_EXECUTION_AUTHORIZED,
    )

    if CPU_ANALYSIS_AUTHORIZED or PAID_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "parallel campaign requires general paid authorization to remain disabled"
        )
    if int(payload.get("n_workers", N_WORKERS)) != N_WORKERS:
        raise PreflightError("parallel campaign uses eight concurrent CPU containers")


def authorization_record() -> dict[str, Any]:
    return {
        "task": TASK_ID,
        "baseline": "8c87e72a349c58b8ba5851dc70eb6c00a931ea63",
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "failed_invocation_preserved": "IPR-03-R5_5-production-1",
        "original_cumulative_campaign_ceiling_usd": 15.0,
        "failed_invocation_cost_usd": 0.00042182,
        "proposed_remaining_expenditure_ceiling_usd": CAMPAIGN_CEILING_USD,
        "explicit_owner_authorization_required_before_launch": True,
        "owner_launch_authorization_recorded": OWNER_LAUNCH_AUTHORIZATION_RECORDED,
        "concurrent_cpu_containers": N_WORKERS,
        "cpu_cores_per_container": 8,
        "memory_gib_per_container": 32,
        "maximum_worker_timeout_seconds": 7200,
        "automatic_retries": 0,
        "detached": True,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": N_PERMUTATIONS,
        "authorization_flags": {
            "PARALLEL_CAMPAIGN_AUTHORIZED": PARALLEL_CAMPAIGN_AUTHORIZED,
            "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED": (
                PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED
            ),
            "OWNER_LAUNCH_AUTHORIZATION_RECORDED": (
                OWNER_LAUNCH_AUTHORIZATION_RECORDED
            ),
            "GPU_ENGINEERING_AUTHORIZED": GPU_ENGINEERING_AUTHORIZED,
            "HARDWARE_BENCHMARK_AUTHORIZED": HARDWARE_BENCHMARK_AUTHORIZED,
        },
        "routing_reextraction": "not_authorized",
        "gpu_engineering_validation": "not_authorized",
        "standalone_calibration": "cancelled",
        "hardware_benchmarking": "not_authorized",
        "t013": "not_authorized",
        "sealed_test_access": "not_authorized",
    }
