"""Authorization for the IPR-03-R5.9 aggregation-only recovery."""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import (
    GPU_ENGINEERING_AUTHORIZED,
    HARDWARE_BENCHMARK_AUTHORIZED,
    PAID_EXECUTE_ENV,
)
from routerinterp.representations.ipr03_r5.aggregation_only import (
    BASELINE_SHA,
    INVOCATION_ID,
    PROPOSED_CEILING_USD,
    TASK_ID,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import CAMPAIGN_ID

# The owner authorized IPR-03-R5.9 aggregation-only execution with a maximum
# additional expenditure of $0.949536. Principal-scientist pre-launch review
# passed at 8830a390a1892c7291138f9d3641d622590bb603.
# Execution authorization is disabled after invocation IPR-03-R5_9-production-1.
# A further invocation requires new authorization.
AGGREGATION_AUTHORIZED = False
AGGREGATION_PAID_EXECUTION_AUTHORIZED = False
OWNER_LAUNCH_AUTHORIZATION_RECORDED = True
CAMPAIGN_EXECUTE_ENV = "IPR03_R5_9_AGGREGATION_EXECUTE"
CAMPAIGN_INVOCATION_ENV = "IPR03_R5_9_AGGREGATION_INVOCATION"


def aggregation_permitted(
    *, campaign_id: str | None, invocation_id: str | None
) -> bool:
    if not (
        AGGREGATION_AUTHORIZED
        and AGGREGATION_PAID_EXECUTION_AUTHORIZED
        and OWNER_LAUNCH_AUTHORIZATION_RECORDED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(CAMPAIGN_EXECUTE_ENV) == "1"
        and os.environ.get(CAMPAIGN_INVOCATION_ENV) == INVOCATION_ID
    ):
        return False
    if GPU_ENGINEERING_AUTHORIZED or HARDWARE_BENCHMARK_AUTHORIZED:
        return False
    return campaign_id == CAMPAIGN_ID and invocation_id == INVOCATION_ID


def require_aggregation_authorized(payload: dict[str, Any]) -> None:
    if not aggregation_permitted(
        campaign_id=payload.get("campaign_id"),
        invocation_id=payload.get("invocation_id"),
    ):
        raise PreflightError(
            "IPR-03-R5.9 aggregation-only recovery refused: owner authorization "
            f"is required and execution is limited to invocation {INVOCATION_ID}"
        )
    if payload.get("kind", "final_aggregation") != "final_aggregation":
        raise PreflightError("aggregation-only recovery refuses statistical units")


def authorization_record() -> dict[str, Any]:
    return {
        "task": TASK_ID,
        "baseline": BASELINE_SHA,
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "proposed_maximum_additional_expenditure_usd": PROPOSED_CEILING_USD,
        "explicit_owner_authorization_required_before_launch": True,
        "owner_launch_authorization_recorded": OWNER_LAUNCH_AUTHORIZATION_RECORDED,
        "authorization_flags": {
            "AGGREGATION_AUTHORIZED": AGGREGATION_AUTHORIZED,
            "AGGREGATION_PAID_EXECUTION_AUTHORIZED": (
                AGGREGATION_PAID_EXECUTION_AUTHORIZED
            ),
            "OWNER_LAUNCH_AUTHORIZATION_RECORDED": OWNER_LAUNCH_AUTHORIZATION_RECORDED,
            "GPU_ENGINEERING_AUTHORIZED": GPU_ENGINEERING_AUTHORIZED,
            "HARDWARE_BENCHMARK_AUTHORIZED": HARDWARE_BENCHMARK_AUTHORIZED,
        },
        "statistical_recomputation": "not_authorized",
        "gpu_execution": "not_authorized",
        "t013": "not_authorized",
        "sealed_test_access": "not_authorized",
    }
