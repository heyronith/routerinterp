"""Authorization locks for the IPR-03-A exploratory pilot."""

from __future__ import annotations

import os

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.spec import (
    AUTHORIZED_CEILING_USD,
    EXPLORATORY_PILOT_AUTHORIZED,
    IPR03_CLEARED,
    OWNER_LAUNCH_AUTHORIZATION_RECORDED,
    PAID_EXECUTION_AUTHORIZED,
    POSITIVE_CONTROL_PATHWAY_SUSPENDED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV

PILOT_EXECUTE_ENV = "IPR03_A_PAID_EXECUTE"


def refuse_paid_execution() -> None:
    if paid_execution_permitted():
        raise PreflightError(
            "IPR-03-A paid execution refuse path was invoked while authorized"
        )
    raise PreflightError("IPR-03-A paid execution is not authorized")


def paid_execution_permitted() -> bool:
    return (
        PAID_EXECUTION_AUTHORIZED
        and EXPLORATORY_PILOT_AUTHORIZED
        and OWNER_LAUNCH_AUTHORIZATION_RECORDED
        and AUTHORIZED_CEILING_USD == 5.00
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(PILOT_EXECUTE_ENV) == "1"
    )


def require_paid_authorized() -> None:
    if not paid_execution_permitted():
        raise PreflightError("IPR-03-A paid execution is not authorized")


def refuse_t013() -> None:
    if T013_STARTED:
        raise PreflightError("T013 lock is not in the required closed state")
    raise PreflightError("T013 remains unauthorized")


def refuse_sealed_test() -> None:
    if SEALED_TEST_ACCESSED:
        raise PreflightError("sealed-test lock is not in the required closed state")
    raise PreflightError("sealed-test access remains unauthorized")


def refuse_positive_control_resume() -> None:
    if not POSITIVE_CONTROL_PATHWAY_SUSPENDED:
        raise PreflightError("positive-control pathway is not suspended")
    raise PreflightError(
        "expert-targeted positive-control remediation remains suspended"
    )


def refuse_ipr03_clearance() -> None:
    if IPR03_CLEARED:
        raise PreflightError("IPR-03 clearance lock is not in the required open state")
    raise PreflightError("IPR-03 remains uncleared")
