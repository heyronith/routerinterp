"""Authorization for the IPR-03-R5.8 durable completion reconciliation."""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import (
    GPU_ENGINEERING_AUTHORIZED,
    HARDWARE_BENCHMARK_AUTHORIZED,
    PAID_EXECUTE_ENV,
)
from routerinterp.representations.ipr03_r5.durable_reconciliation import (
    BASELINE_SHA,
    INVOCATION_ID,
    ORIGINAL_CUMULATIVE_CEILING_USD,
    R55_SETTLED_USD,
    R56_SETTLED_USD,
    R57_SETTLED_USD,
    RECOVERY_CEILING_USD,
    TASK_ID,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_ID,
    N_BOOTSTRAP,
    N_PERMUTATIONS,
    N_WORKERS,
    SELECTED_ITERATION,
)

# The owner authorized R5.8 execution with a maximum additional expenditure
# of $12.41553629 on 2026-12-22. Principal-scientist pre-launch review passed.
# The campaign ended with stopped_aggregation_failure. Execution authorization
# is disabled. The owner authorization remains recorded as historical evidence.
# A further invocation requires new authorization.
RECOVERY_AUTHORIZED = False
RECOVERY_PAID_EXECUTION_AUTHORIZED = False
OWNER_LAUNCH_AUTHORIZATION_RECORDED = True
CAMPAIGN_EXECUTE_ENV = "IPR03_R5_8_CAMPAIGN_EXECUTE"
CAMPAIGN_INVOCATION_ENV = "IPR03_R5_8_CAMPAIGN_INVOCATION"


def recovery_permitted(*, campaign_id: str | None, invocation_id: str | None) -> bool:
    if not (
        RECOVERY_AUTHORIZED
        and RECOVERY_PAID_EXECUTION_AUTHORIZED
        and OWNER_LAUNCH_AUTHORIZATION_RECORDED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(CAMPAIGN_EXECUTE_ENV) == "1"
        and os.environ.get(CAMPAIGN_INVOCATION_ENV) == INVOCATION_ID
    ):
        return False
    if GPU_ENGINEERING_AUTHORIZED or HARDWARE_BENCHMARK_AUTHORIZED:
        return False
    return campaign_id == CAMPAIGN_ID and invocation_id == INVOCATION_ID


def require_recovery_authorized(payload: dict[str, Any]) -> None:
    if not recovery_permitted(
        campaign_id=payload.get("campaign_id"),
        invocation_id=payload.get("invocation_id"),
    ):
        raise PreflightError(
            "IPR-03-R5.8 durable completion reconciliation refused: "
            "owner authorization is "
            f"required and execution is limited to invocation {INVOCATION_ID}"
        )
    if int(payload.get("n_bootstrap", N_BOOTSTRAP)) != N_BOOTSTRAP:
        raise PreflightError("recovery requires 2,000 bootstrap replicates")
    if int(payload.get("n_permutations", N_PERMUTATIONS)) != N_PERMUTATIONS:
        raise PreflightError("recovery requires 200 permutations")
    if int(payload.get("selected_iteration", SELECTED_ITERATION)) != SELECTED_ITERATION:
        raise PreflightError("recovery selected iteration is fixed at 0")
    from routerinterp.representations.ipr03_r4.spec import (
        CPU_ANALYSIS_AUTHORIZED,
        PAID_EXECUTION_AUTHORIZED,
    )

    if CPU_ANALYSIS_AUTHORIZED or PAID_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "recovery requires general paid authorization to remain disabled"
        )
    if int(payload.get("n_workers", N_WORKERS)) != N_WORKERS:
        raise PreflightError("recovery uses eight concurrent CPU containers")


def authorization_record() -> dict[str, Any]:
    return {
        "task": TASK_ID,
        "baseline": BASELINE_SHA,
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "preserved_invocations": [
            "IPR-03-R5_5-production-1",
            "IPR-03-R5_6-production-1",
            "IPR-03-R5_7-production-1",
        ],
        "original_cumulative_campaign_ceiling_usd": ORIGINAL_CUMULATIVE_CEILING_USD,
        "r55_settled_usd": R55_SETTLED_USD,
        "r56_settled_usd": R56_SETTLED_USD,
        "r57_settled_usd": R57_SETTLED_USD,
        "maximum_additional_expenditure_usd": RECOVERY_CEILING_USD,
        "explicit_owner_authorization_required_before_launch": True,
        "owner_launch_authorization_recorded": OWNER_LAUNCH_AUTHORIZATION_RECORDED,
        "concurrent_cpu_containers": N_WORKERS,
        "cpu_cores_per_container": 8,
        "memory_gib_per_container": 32,
        "maximum_worker_timeout_seconds": 7200,
        "orchestrator_nonpreemptible": True,
        "worker_nonpreemptible": False,
        "orchestrator_price_multiplier": 3.0,
        "automatic_retries_of_scientific_failures": 0,
        "repeat_pilot": False,
        "detached": True,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": N_PERMUTATIONS,
        "authorization_flags": {
            "RECOVERY_AUTHORIZED": RECOVERY_AUTHORIZED,
            "RECOVERY_PAID_EXECUTION_AUTHORIZED": RECOVERY_PAID_EXECUTION_AUTHORIZED,
            "OWNER_LAUNCH_AUTHORIZATION_RECORDED": OWNER_LAUNCH_AUTHORIZATION_RECORDED,
            "GPU_ENGINEERING_AUTHORIZED": GPU_ENGINEERING_AUTHORIZED,
            "HARDWARE_BENCHMARK_AUTHORIZED": HARDWARE_BENCHMARK_AUTHORIZED,
        },
        "routing_reextraction": "not_authorized",
        "gpu_engineering_validation": "not_authorized",
        "standalone_calibration": "not_authorized",
        "hardware_benchmarking": "not_authorized",
        "t013": "not_authorized",
        "sealed_test_access": "not_authorized",
    }
