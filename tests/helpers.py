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


def s0_campaign_approval_row(**overrides: object) -> dict[str, object]:
    """Active T005-S0-total campaign row for mocked execution-path tests."""
    row = default_approval_row(
        task_id="T005-S0",
        run_id="T005-S0-total",
        approved_by="user+research-lead",
        max_budget_usd=5.0,
        max_runtime_seconds=3600.0,
        max_cpu_cores=8.0,
        max_memory_gib=64.0,
        max_containers=1,
        min_containers=0,
        retries=0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        startup_overhead_seconds=300.0,
        storage_gib_months=20.0,
        network_egress_gib=20.0,
        workspace_id="ronithworks",
        status="active",
    )
    row.update(overrides)
    return row


def s0_operation_approval_row(
    operation: str = "volume_create", **overrides: object
) -> dict[str, object]:
    """Active per-operation T005-S0 approval matching constructed resource specs."""
    from routerinterp.execution.s0_lifecycle import (
        OPERATION_RUN_IDS,
        OperationName,
        resource_spec_for,
    )

    op: OperationName = operation  # type: ignore[assignment]
    spec = resource_spec_for(op)
    row = default_approval_row(
        task_id="T005-S0",
        run_id=OPERATION_RUN_IDS[op],
        approved_by="user+research-lead",
        max_budget_usd=2.0,
        max_runtime_seconds=spec.max_runtime_seconds,
        max_cpu_cores=spec.cpu_cores,
        max_memory_gib=spec.memory_gib,
        gpu=spec.gpu,
        max_containers=spec.max_containers,
        min_containers=spec.min_containers,
        retries=spec.retries,
        scaledown_window_seconds=spec.scaledown_window_seconds,
        startup_timeout_seconds=spec.startup_timeout_seconds,
        startup_overhead_seconds=spec.startup_overhead_seconds,
        storage_gib_months=spec.storage_gib_months,
        network_egress_gib=spec.network_egress_gib,
        workspace_id="ronithworks",
        status="active",
    )
    # Budgets must cover estimate_cost(spec).
    if op == "volume_create":
        row["max_budget_usd"] = 1.85
    elif op == "image_create":
        row["max_budget_usd"] = 0.40
    elif op == "checkpoint_download":
        row["max_budget_usd"] = 1.50
    elif op == "l40s_smoke":
        row["max_budget_usd"] = 1.20
    row.update(overrides)
    return row
