"""Fail-closed T010-A expenditure authorization and termination controls."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.approvals import (
    is_activatable,
    load_approvals,
    lookup_approval,
)
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    FULL_RUN_ID,
    SMOKE_RUN_ID,
    TASK_ID,
    TASK_LABEL,
)

PRETRAINED_RUN_IDS = frozenset({SMOKE_RUN_ID, FULL_RUN_ID})


def budget_status() -> dict[str, Any]:
    rows = load_approvals()
    t010 = [
        {
            "task_id": row.task_id,
            "run_id": row.run_id,
            "max_budget_usd": row.max_budget_usd,
            "status": row.status,
            "disabled": row.disabled,
            "activatable": is_activatable(row),
        }
        for row in rows
        if row.task_id == TASK_ID
    ]
    return {
        "task": TASK_LABEL,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "gpu_jobs_authorized": False,
        "pretrained_extraction_authorized": False,
        "fail_closed": True,
        "t010_authorization_rows": t010,
        "any_activatable_t010_row": any(row["activatable"] for row in t010),
    }


def require_pretrained_extraction_authorization(
    run_id: str,
    *,
    requested_usd: float = 0.0,
) -> None:
    """Refuse pretrained extraction unless T010-A has a positive spend grant."""
    if run_id not in PRETRAINED_RUN_IDS:
        raise PreflightError(f"Unapproved T010 run identifier: {run_id}")
    if AUTHORIZED_EXPENDITURE_USD <= 0.0:
        raise PreflightError(
            "T010-A authorized expenditure is $0; pretrained extraction "
            "and GPU jobs are refused"
        )
    if requested_usd > AUTHORIZED_EXPENDITURE_USD:
        raise PreflightError(
            "requested expenditure exceeds T010-A authorization"
        )
    record = lookup_approval(TASK_ID, run_id)
    if not is_activatable(record):
        raise PreflightError(
            f"T010 run authorization is not active: {run_id}"
        )
    if float(record.max_budget_usd) <= 0.0:
        raise PreflightError("Zero authorization blocks remote submission")


def launch_pretrained_extraction(run_id: str) -> None:
    """GPU/pretrained launch entry. Always fail-closed under T010-A."""
    require_pretrained_extraction_authorization(run_id)
    raise PreflightError(
        "T010-A implements extraction infrastructure only; "
        "pretrained GPU execution is not launched by this task"
    )


def terminate_reason_or_none(
    *,
    spent_usd: float,
    wall_seconds: float,
    max_wall_seconds: float | None,
    stop_requested: bool,
) -> str | None:
    if stop_requested:
        return "stop_requested"
    if spent_usd > AUTHORIZED_EXPENDITURE_USD:
        return "expenditure_exceeded"
    if max_wall_seconds is not None and wall_seconds > max_wall_seconds:
        return "runtime_exceeded"
    return None
