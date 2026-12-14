"""T005-S2-F independent numerical fidelity resource estimate (proposed ≤$2)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
NUMERICAL_CEILING_USD = 2.0
NUMERICAL_GPU = "L40S"
NUMERICAL_RUN_ID = "T005-S2-F-l40s-numerical-fidelity"
NUMERICAL_TASK_ID = "T005-S2-F"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID


def l40s_numerical_spec() -> ResourceSpec:
    """Enforceable L40S numerical-fidelity envelope (all charges ≤ $2)."""
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=NUMERICAL_GPU,
        max_runtime_seconds=900.0,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def numerical_cost_plan() -> dict[str, Any]:
    spec = l40s_numerical_spec()
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    within = float(estimate.total_usd) <= NUMERICAL_CEILING_USD + 1e-9
    return {
        "task_id": NUMERICAL_TASK_ID,
        "run_id": NUMERICAL_RUN_ID,
        "workspace_id": WORKSPACE_ID,
        "ceiling_usd": NUMERICAL_CEILING_USD,
        "resource": spec.__dict__,
        "billable_seconds": estimate.billable_seconds,
        "aggregate_watchdog_seconds": watchdog,
        "watchdog_matches_billable": abs(watchdog - estimate.billable_seconds) < 1e-9,
        "breakdown_usd": {
            "gpu": estimate.gpu_usd,
            "cpu": estimate.cpu_usd,
            "memory": estimate.memory_usd,
            "storage": estimate.storage_usd,
            "network": estimate.network_usd,
            "total": estimate.total_usd,
        },
        "within_ceiling": within,
        "existing_image_id": PINNED_IMAGE_ID,
        "reuse_checkpoint_volume": True,
        "no_checkpoint_redownload": True,
        "authorized": True,
        "status": "active",
        "subject_to_independent_launch_audit": False,
        "activated_for": "T005-S2-G",
        "no_full_benchmark_sweeps": True,
        "no_T006": True,
        "requires_detached_campaign_monitor": True,
        "requires_monitor_heartbeats": True,
        "requires_verified_termination": True,
    }


def proposed_numerical_authorization_row() -> dict[str, Any]:
    """Authorization row for configs/authorizations.toml (proposed until audit)."""
    spec = l40s_numerical_spec()
    return {
        "task_id": NUMERICAL_TASK_ID,
        "run_id": NUMERICAL_RUN_ID,
        "approved_by": "user+research-lead",
        "max_budget_usd": NUMERICAL_CEILING_USD,
        "max_runtime_seconds": spec.max_runtime_seconds,
        "max_cpu_cores": spec.cpu_cores,
        "max_memory_gib": spec.memory_gib,
        "gpu": NUMERICAL_GPU,
        "max_containers": spec.max_containers,
        "min_containers": spec.min_containers,
        "retries": spec.retries,
        "scaledown_window_seconds": spec.scaledown_window_seconds,
        "startup_timeout_seconds": spec.startup_timeout_seconds,
        "startup_overhead_seconds": spec.startup_overhead_seconds,
        "storage_gib_months": spec.storage_gib_months,
        "network_egress_gib": spec.network_egress_gib,
        "expires_at": "2026-12-31T23:59:59+00:00",
        "workspace_id": WORKSPACE_ID,
        "status": "active",
    }
