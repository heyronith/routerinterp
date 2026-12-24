"""Authorization locks for the IPR-03 relative-dose successor."""

from __future__ import annotations

import os

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV
from routerinterp.representations.ipr03_relative.spec import (
    INDEPENDENT_PRELAUNCH_REVIEW_CLEARED,
    PAID_EXECUTION_AUTHORIZED,
    RANGE_CONSTRAINT_REVISION_APPROVED,
    RELATIVE_EVALUATION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)

RELATIVE_EXECUTE_ENV = "IPR03_RELATIVE_PAID_EXECUTE"


def relative_paid_permitted() -> bool:
    return (
        PAID_EXECUTION_AUTHORIZED
        and RELATIVE_EVALUATION_AUTHORIZED
        and RANGE_CONSTRAINT_REVISION_APPROVED
        and INDEPENDENT_PRELAUNCH_REVIEW_CLEARED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(RELATIVE_EXECUTE_ENV) == "1"
    )


def require_relative_authorized() -> None:
    if not relative_paid_permitted():
        raise PreflightError(
            "relative-dose evaluation refused: paid execution is not authorized"
        )


def require_evaluation_locked() -> None:
    if (
        RELATIVE_EVALUATION_AUTHORIZED
        or PAID_EXECUTION_AUTHORIZED
        or RANGE_CONSTRAINT_REVISION_APPROVED
        or INDEPENDENT_PRELAUNCH_REVIEW_CLEARED
    ):
        raise PreflightError(
            "relative-dose evaluation lock is not in the required closed state"
        )


def refuse_t013() -> None:
    if T013_STARTED:
        raise PreflightError("T013 lock is not in the required closed state")
    raise PreflightError("T013 remains unauthorized")


def refuse_sealed_test() -> None:
    if SEALED_TEST_ACCESSED:
        raise PreflightError("sealed-test lock is not in the required closed state")
    raise PreflightError("sealed-test access remains unauthorized")
