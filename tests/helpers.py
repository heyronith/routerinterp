"""Synthetic approval helpers for local tests."""

from __future__ import annotations

from pathlib import Path

from routerinterp.execution.approvals import write_approvals
from routerinterp.execution.budget import default_resource_spec
from routerinterp.execution.lifecycle import CAMPAIGN_RUN_ID


def default_approval_row(**overrides: object) -> dict[str, object]:
    spec = default_resource_spec()
    row: dict[str, object] = {
        "task_id": "T999",
        "run_id": "run-approved",
        "approved_by": "research-lead",
        "max_budget_usd": 1.0,
        "max_runtime_seconds": spec.max_runtime_seconds,
        "max_cpu_cores": spec.cpu_cores,
        "max_memory_gib": spec.memory_gib,
        "max_containers": spec.max_containers,
        "min_containers": spec.min_containers,
        "retries": spec.retries,
        "scaledown_window_seconds": spec.scaledown_window_seconds,
        "startup_timeout_seconds": spec.startup_timeout_seconds,
        "startup_overhead_seconds": spec.startup_overhead_seconds,
        "storage_gib_months": 0.0,
        "network_egress_gib": 0.0,
    }
    row.update(overrides)
    return row


def write_default_approvals(path: Path, **overrides: object) -> None:
    write_approvals(path, [default_approval_row(**overrides)])


def campaign_approval_row(**overrides: object) -> dict[str, object]:
    """Minimal valid T005-B-total campaign authorization row."""
    row = default_approval_row(
        task_id="T005-B",
        run_id=CAMPAIGN_RUN_ID,
        max_budget_usd=15.0,
        max_runtime_seconds=3600.0,
        max_cpu_cores=64.0,
        max_memory_gib=64.0,
    )
    row.update(overrides)
    return row


def write_t005b_approvals(
    path: Path,
    *,
    operation: dict[str, object],
    campaign: dict[str, object] | None = None,
) -> None:
    """Write campaign + per-operation approvals required by T005-A-R3+."""
    rows = [
        campaign_approval_row(**(campaign or {})),
        default_approval_row(**operation),
    ]
    write_approvals(path, rows)
