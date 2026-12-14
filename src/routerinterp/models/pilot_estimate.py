"""T005-S2-D behavioral fidelity pilot resource estimate.

Prepare-only ($0) until the proposed ≤$2 authorization is activated.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
PILOT_CEILING_USD = 2.0
PILOT_GPU = "L40S"
PILOT_RUN_ID = "T005-S2-D-l40s-behavioral-pilot"
PILOT_TASK_ID = "T005-S2-D"
# Reuse S1/S2-C image — do not rebuild.
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID


def l40s_pilot_spec() -> ResourceSpec:
    """Enforceable L40S behavioral-pilot envelope (all charges ≤ $2)."""
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=PILOT_GPU,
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


def pilot_cost_plan() -> dict[str, Any]:
    spec = l40s_pilot_spec()
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    within = float(estimate.total_usd) <= PILOT_CEILING_USD + 1e-9
    # Measured S2-C stage costs (with debug) for the N=100 pilots.
    measured_components = {
        "hellaswag_n100_usd_with_debug": 0.22430851749652342,
        "arc_easy_n100_paired_usd_with_debug": 0.28424211499304686,
        "source": "execution_records/t005s2c/cost_projections_recalibrated.json",
    }
    measured_sum = (
        measured_components["hellaswag_n100_usd_with_debug"]
        + measured_components["arc_easy_n100_paired_usd_with_debug"]
    )
    return {
        "task_id": PILOT_TASK_ID,
        "run_id": PILOT_RUN_ID,
        "workspace_id": WORKSPACE_ID,
        "ceiling_usd": PILOT_CEILING_USD,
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
        "measured_stage_costs_usd": measured_components,
        "measured_stages_sum_usd": measured_sum,
        "measured_stages_within_ceiling": measured_sum <= PILOT_CEILING_USD,
        "within_ceiling": within and measured_sum <= PILOT_CEILING_USD,
        "existing_image_id": PINNED_IMAGE_ID,
        "reuse_checkpoint_volume": True,
        "no_checkpoint_redownload": True,
        "authorized": True,
        "status": "active",
        "diagnostic_pilot_only": True,
        "no_full_benchmark_sweeps": True,
        "no_T006": True,
    }


def proposed_pilot_authorization_row() -> dict[str, Any]:
    """Authorization row for configs/authorizations.toml (activated for T005-S2-E)."""
    spec = l40s_pilot_spec()
    return {
        "task_id": PILOT_TASK_ID,
        "run_id": PILOT_RUN_ID,
        "approved_by": "user+research-lead",
        "max_budget_usd": PILOT_CEILING_USD,
        "max_runtime_seconds": spec.max_runtime_seconds,
        "max_cpu_cores": spec.cpu_cores,
        "max_memory_gib": spec.memory_gib,
        "gpu": PILOT_GPU,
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
