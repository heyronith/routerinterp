"""Authorization locks for the IPR-03 calibration campaign."""

from __future__ import annotations

import os

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_calibration.spec import (
    PAID_EXECUTION_AUTHORIZED,
    PROSPECTIVE_EVALUATION_AUTHORIZED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV

CALIBRATION_EXECUTE_ENV = "IPR03_CALIBRATION_PAID_EXECUTE"


def calibration_paid_permitted() -> bool:
    return (
        PAID_EXECUTION_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(CALIBRATION_EXECUTE_ENV) == "1"
    )


def require_calibration_authorized() -> None:
    if not calibration_paid_permitted():
        raise PreflightError(
            "calibration campaign refused: paid execution is not authorized"
        )


def require_prospective_evaluation_locked() -> None:
    if PROSPECTIVE_EVALUATION_AUTHORIZED:
        raise PreflightError(
            "prospective evaluation lock is not in the required closed state"
        )


def refuse_prospective_evaluation() -> None:
    require_prospective_evaluation_locked()
    raise PreflightError(
        "48-prompt prospective evaluation remains locked until calibration "
        "evidence is independently reviewed"
    )


def refuse_t013() -> None:
    if T013_STARTED:
        raise PreflightError("T013 lock is not in the required closed state")
    raise PreflightError("T013 remains unauthorized")
