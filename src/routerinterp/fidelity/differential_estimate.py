"""L40S differential-study resource estimate (ITR-01-R1-A; $0 prepare)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.fidelity.differential_study import cost_envelope_differential_study
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
DIFFERENTIAL_CEILING_USD = 5.0
DIFFERENTIAL_GPU = "L40S"
DIFFERENTIAL_RUN_ID = "ITR-01-R1-A-l40s-differential"
DIFFERENTIAL_TASK_ID = "ITR-01-R1-A"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID


def l40s_differential_spec() -> ResourceSpec:
    """Enforceable L40S differential envelope (≤ $5 guidance, no spend yet)."""
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=DIFFERENTIAL_GPU,
        max_runtime_seconds=3600.0,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def differential_cost_plan() -> dict[str, Any]:
    spec = l40s_differential_spec()
    envelope = cost_envelope_differential_study()
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    return {
        "task_id": DIFFERENTIAL_TASK_ID,
        "run_id": DIFFERENTIAL_RUN_ID,
        "workspace_id": WORKSPACE_ID,
        "gpu": DIFFERENTIAL_GPU,
        "existing_image_id": PINNED_IMAGE_ID,
        "resource_spec": spec.__dict__,
        "spec_estimate_usd": asdict(estimate),
        "recalculated_forward_envelope": envelope,
        "aggregate_watchdog_seconds": watchdog,
        "ceiling_usd": DIFFERENTIAL_CEILING_USD,
        "authorized": False,
        "status": "proposed",
        "paid_execution": False,
        "within_ceiling": bool(envelope.get("within_five_dollars_without_build")),
        "retries": 0,
        "no_automatic_retries": True,
        "no_T006": True,
        "detached_execution": True,
        "durable_checkpoints": True,
        "verified_termination_required": True,
    }
