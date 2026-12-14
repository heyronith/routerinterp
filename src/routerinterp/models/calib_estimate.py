"""T005-S2-B-R1 calibration-only resource estimate (local; $0 prepare)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
CALIBRATION_CEILING_USD = 2.0
CALIBRATION_GPU = "L40S"
CALIBRATION_RUN_ID = "T005-S2-B-R1-l40s-calibration"
CALIBRATION_TASK_ID = "T005-S2-B-R1"
# Existing S1 image — reuse; do not rebuild.
PINNED_EXISTING_IMAGE_ID = "im-9L567yuhHDNcr53kiOtBEC"


def l40s_calibration_spec() -> ResourceSpec:
    """Enforceable L40S calibration envelope (all resource charges ≤ $2)."""
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=CALIBRATION_GPU,
        max_runtime_seconds=1200.0,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,  # volume already provisioned
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def calibration_cost_plan() -> dict[str, Any]:
    spec = l40s_calibration_spec()
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    within = float(estimate.total_usd) <= CALIBRATION_CEILING_USD + 1e-9
    return {
        "task_id": CALIBRATION_TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "workspace_id": WORKSPACE_ID,
        "ceiling_usd": CALIBRATION_CEILING_USD,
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
        "existing_image_id": PINNED_EXISTING_IMAGE_ID,
        "reuse_checkpoint_volume": True,
        "no_checkpoint_redownload": True,
        "authorized": True,
        "status": "active",
    }


def proposed_authorization_row() -> dict[str, Any]:
    """Authorization row mirroring configs/authorizations.toml (activated for S2-C)."""
    spec = l40s_calibration_spec()
    return {
        "task_id": CALIBRATION_TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "approved_by": "user+research-lead",
        "max_budget_usd": CALIBRATION_CEILING_USD,
        "max_runtime_seconds": spec.max_runtime_seconds,
        "max_cpu_cores": spec.cpu_cores,
        "max_memory_gib": spec.memory_gib,
        "gpu": CALIBRATION_GPU,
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
