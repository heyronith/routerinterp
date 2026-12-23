"""Owner authorization for the remaining consolidated IPR-03 campaign."""

from __future__ import annotations

import os

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import (
    GPU_ENGINEERING_EXECUTE_ENV,
    PAID_EXECUTE_ENV,
)
from routerinterp.representations.ipr03_r5.reextraction import REEXTRACTION_EXECUTE_ENV

TASK_ID = "IPR-03-integration"
CAMPAIGN_ID = "IPR-03-integration"
REVIEWED_IMPLEMENTATION_COMMIT = "0a929b35a6a69b1ea4d409d588bf16ba8b2cb6c8"
AUTHORIZED_ADDITIONAL_EXPENDITURE_USD = 10.0
PLANNED_CEILING_USD = 6.49

# The owner authorized the remaining consolidated IPR-03 campaign with a
# maximum additional expenditure of $10. Principal-scientist pre-launch review
# passed at 0a929b35a6a69b1ea4d409d588bf16ba8b2cb6c8.
# Paid execution is disabled after the P2-F2 scientific gate failure.
REMAINING_CAMPAIGN_AUTHORIZED = True
REMAINING_CAMPAIGN_PAID_EXECUTION_AUTHORIZED = False
OWNER_LAUNCH_AUTHORIZATION_RECORDED = True


def remaining_campaign_paid_permitted() -> bool:
    return (
        REMAINING_CAMPAIGN_AUTHORIZED
        and REMAINING_CAMPAIGN_PAID_EXECUTION_AUTHORIZED
        and OWNER_LAUNCH_AUTHORIZATION_RECORDED
    )


def remaining_reextraction_permitted() -> bool:
    return (
        remaining_campaign_paid_permitted()
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(REEXTRACTION_EXECUTE_ENV) == "1"
    )


def remaining_gpu_engineering_permitted() -> bool:
    return (
        remaining_campaign_paid_permitted()
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(GPU_ENGINEERING_EXECUTE_ENV) == "1"
    )


def require_remaining_campaign_authorized() -> None:
    if not remaining_campaign_paid_permitted():
        raise PreflightError(
            "remaining campaign refused: paid execution is not authorized"
        )
