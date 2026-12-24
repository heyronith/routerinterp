"""Authorization locks for the IPR-03-A exploratory amendment."""

from __future__ import annotations

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.spec import (
    EXPLORATORY_PILOT_AUTHORIZED,
    IPR03_CLEARED,
    PAID_EXECUTION_AUTHORIZED,
    POSITIVE_CONTROL_PATHWAY_SUSPENDED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)


def refuse_paid_execution() -> None:
    if PAID_EXECUTION_AUTHORIZED or EXPLORATORY_PILOT_AUTHORIZED:
        raise PreflightError("IPR-03-A paid lock is not in the required closed state")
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
