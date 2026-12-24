"""Authorization locks for the IPR-03 prospective evaluation."""

from __future__ import annotations

import os

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prospective.spec import (
    PAID_EXECUTION_AUTHORIZED,
    PROSPECTIVE_EVALUATION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV

PROSPECTIVE_EXECUTE_ENV = "IPR03_PROSPECTIVE_PAID_EXECUTE"


def prospective_paid_permitted() -> bool:
    return (
        PAID_EXECUTION_AUTHORIZED
        and PROSPECTIVE_EVALUATION_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(PROSPECTIVE_EXECUTE_ENV) == "1"
    )


def require_prospective_authorized() -> None:
    if not prospective_paid_permitted():
        raise PreflightError(
            "prospective evaluation refused: paid execution is not authorized"
        )


def require_evaluation_locked() -> None:
    if PROSPECTIVE_EVALUATION_AUTHORIZED or PAID_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "prospective evaluation lock is not in the required closed state"
        )


def refuse_t013() -> None:
    if T013_STARTED:
        raise PreflightError("T013 lock is not in the required closed state")
    raise PreflightError("T013 remains unauthorized")


def refuse_sealed_test() -> None:
    if SEALED_TEST_ACCESSED:
        raise PreflightError("sealed-test lock is not in the required closed state")
    raise PreflightError("sealed-test access remains unauthorized")
