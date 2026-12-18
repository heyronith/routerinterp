"""Budget safeguards for T011-R2 (execution blocked at $0 without auth)."""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.spec import (
    GPU_EXECUTION_AUTHORIZED,
    PAID_EXECUTE_ENV,
    PILOT_PLANNING_CEILING_USD,
)


def require_zero_budget_or_authorized(*, projected_usd: float) -> dict[str, Any]:
    """Refuse paid work unless explicitly authorized later.

    T011-R2-A is $0. The retained pilot ceiling is recorded but not spendable.
    """
    if projected_usd < 0:
        raise PreflightError("projected_usd must be non-negative")
    authorized = (
        bool(GPU_EXECUTION_AUTHORIZED) and os.environ.get(PAID_EXECUTE_ENV) == "1"
    )
    if projected_usd > 0 and not authorized:
        raise PreflightError(
            "T011-R2 GPU/paid execution is not authorized under the $0 "
            f"protocol-finalization budget (projected ${projected_usd:.4f}; "
            f"retained pilot ceiling ${PILOT_PLANNING_CEILING_USD:.2f} "
            "awaits a later authorization)"
        )
    if projected_usd > PILOT_PLANNING_CEILING_USD:
        raise PreflightError(
            f"projected ${projected_usd:.4f} exceeds retained pilot ceiling "
            f"${PILOT_PLANNING_CEILING_USD:.2f}"
        )
    return {
        "ok": True,
        "authorized": authorized,
        "projected_usd": projected_usd,
        "pilot_planning_ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "budget_usd_this_task": 0.0,
    }
