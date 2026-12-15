"""ITR-01-R3 behavioral-only campaign resource estimate (≤$3)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
BEHAVIORAL_CAMPAIGN_CEILING_USD = 3.0
# First launch aborted after ledger consume (~$2.09) with no GPU work; continuation
# uses a fresh run_id within remaining campaign headroom (ledger forbids re-consume).
BEHAVIORAL_CEILING_USD = 0.90
BEHAVIORAL_GPU = "L40S"
BEHAVIORAL_RUN_ID = "ITR-01-R3-l40s-path-c-behavioral-cont"
BEHAVIORAL_TASK_ID = "ITR-01-R3"
BEHAVIORAL_PRIOR_RUN_ID = "ITR-01-R3-l40s-path-c-behavioral"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID


def l40s_behavioral_spec() -> ResourceSpec:
    """Enforceable L40S behavioral-only continuation envelope (≤ remaining $0.90)."""
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=BEHAVIORAL_GPU,
        # ~840s fits ≤$0.90 and covers ~2600 B=1 forwards at 0.164 s/forward + load.
        max_runtime_seconds=840.0,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def behavioral_cost_plan() -> dict[str, Any]:
    spec = l40s_behavioral_spec()
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    within = float(estimate.total_usd) <= BEHAVIORAL_CEILING_USD + 1e-9
    return {
        "task_id": BEHAVIORAL_TASK_ID,
        "run_id": BEHAVIORAL_RUN_ID,
        "workspace_id": WORKSPACE_ID,
        "gpu": BEHAVIORAL_GPU,
        "existing_image_id": PINNED_IMAGE_ID,
        "resource_spec": spec.__dict__,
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
        "ceiling_usd": BEHAVIORAL_CEILING_USD,
        "campaign_ceiling_usd": BEHAVIORAL_CAMPAIGN_CEILING_USD,
        "prior_run_id": BEHAVIORAL_PRIOR_RUN_ID,
        "within_ceiling": within,
        "scope": "behavioral_only_path_c_b1_continuation",
        "no_stock_xllm_install": True,
        "no_differential_rerun": True,
        "no_automatic_retries": True,
        "no_T006": True,
        "detached_execution": True,
        "durable_checkpoints": True,
        "verified_termination_required": True,
        "authorized": False,
        "status": "proposed",
        "paid_execution": False,
    }


def proposed_authorization_row() -> dict[str, Any]:
    spec = l40s_behavioral_spec()
    return {
        "task_id": BEHAVIORAL_TASK_ID,
        "run_id": BEHAVIORAL_RUN_ID,
        "approved_by": "user+research-lead",
        "max_budget_usd": BEHAVIORAL_CEILING_USD,
        "max_runtime_seconds": spec.max_runtime_seconds,
        "max_cpu_cores": spec.cpu_cores,
        "max_memory_gib": spec.memory_gib,
        "gpu": BEHAVIORAL_GPU,
        "max_containers": spec.max_containers,
        "min_containers": spec.min_containers,
        "retries": 0,
        "scaledown_window_seconds": spec.scaledown_window_seconds,
        "startup_timeout_seconds": spec.startup_timeout_seconds,
        "startup_overhead_seconds": spec.startup_overhead_seconds,
        "storage_gib_months": spec.storage_gib_months,
        "network_egress_gib": spec.network_egress_gib,
        "expires_at": "2026-12-31T23:59:59+00:00",
        "workspace_id": WORKSPACE_ID,
        "status": "proposed",
    }
