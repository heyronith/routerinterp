"""Budget safeguards for T011-R2 (execution blocked at $0 without auth)."""

from __future__ import annotations

import math
import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.spec import (
    GPU_EXECUTION_AUTHORIZED,
    PAID_EXECUTE_ENV,
    PILOT_PLANNING_CEILING_USD,
)


def _require_finite_non_negative(name: str, value: Any) -> float:
    if value is None:
        raise PreflightError(f"Missing required numeric field: {name}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PreflightError(f"Invalid numeric field {name}: {value!r}") from exc
    if not math.isfinite(number):
        raise PreflightError(f"Non-finite value for {name}: {value!r}")
    if number < 0:
        raise PreflightError(f"Negative value for {name}: {number}")
    return number


def validate_budget_inputs(
    *,
    projected_usd: Any,
    ceiling_usd: Any = PILOT_PLANNING_CEILING_USD,
    already_spent_usd: Any = 0.0,
) -> dict[str, float]:
    """Reject missing or non-finite budget inputs before any spend decision."""
    projected = _require_finite_non_negative("projected_usd", projected_usd)
    ceiling = _require_finite_non_negative("ceiling_usd", ceiling_usd)
    spent = _require_finite_non_negative("already_spent_usd", already_spent_usd)
    return {
        "projected_usd": projected,
        "ceiling_usd": ceiling,
        "already_spent_usd": spent,
        "remaining_usd": ceiling - spent,
    }


def require_zero_budget_or_authorized(*, projected_usd: Any) -> dict[str, Any]:
    """Refuse paid work unless explicitly authorized later.

    This gate is $0. The owner-amended pilot ceiling ($15) is recorded but
    not spendable until post-audit authorization.
    """
    parsed = validate_budget_inputs(projected_usd=projected_usd)
    projected = parsed["projected_usd"]
    authorized = (
        bool(GPU_EXECUTION_AUTHORIZED) and os.environ.get(PAID_EXECUTE_ENV) == "1"
    )
    if projected > 0 and not authorized:
        raise PreflightError(
            "T011-R2 GPU/paid execution is not authorized under the $0 "
            f"execution-gate budget (projected ${projected:.4f}; "
            f"pilot ceiling ${PILOT_PLANNING_CEILING_USD:.2f} "
            "awaits post-audit authorization)"
        )
    if projected > PILOT_PLANNING_CEILING_USD:
        raise PreflightError(
            f"projected ${projected:.4f} exceeds pilot ceiling "
            f"${PILOT_PLANNING_CEILING_USD:.2f}"
        )
    return {
        "ok": True,
        "authorized": authorized,
        "projected_usd": projected,
        "pilot_planning_ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "budget_usd_this_task": 0.0,
        **parsed,
    }
