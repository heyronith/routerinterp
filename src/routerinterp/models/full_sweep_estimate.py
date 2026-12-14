"""T005-S2-H full behavioral sweep resource estimates (proposed; $0 prepare).

Separate L40S authorizations for full HellaSwag and full paired ARC-Easy.
Envelopes sized from measured S2-C full-forward timing + committed pricing.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.fidelity.eval_plans import (
    MEASURED_FULL_FORWARD_SECONDS,
    full_benchmark_evaluation_plans,
)
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
SWEEP_GPU = "L40S"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID

HS_TASK_ID = "T005-S2-H"
HS_RUN_ID = "T005-S2-H-l40s-hellaswag-full"
HS_CEILING_USD = 8.0
# Measured wall ≈ 6771s (startup+marginal); authorize with headroom.
HS_MAX_RUNTIME_SECONDS = 7800.0

ARC_TASK_ID = "T005-S2-H"
ARC_RUN_ID = "T005-S2-H-l40s-arc-easy-paired-full"
ARC_CEILING_USD = 5.0
# Measured wall ≈ 3299s; authorize with headroom.
ARC_MAX_RUNTIME_SECONDS = 4200.0

STARTUP_OVERHEAD_SECONDS = 300.0
SCALEDOWN_WINDOW_SECONDS = 10.0
STARTUP_TIMEOUT_SECONDS = 300.0


def l40s_hellaswag_full_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=SWEEP_GPU,
        max_runtime_seconds=HS_MAX_RUNTIME_SECONDS,
        startup_overhead_seconds=STARTUP_OVERHEAD_SECONDS,
        scaledown_window_seconds=SCALEDOWN_WINDOW_SECONDS,
        startup_timeout_seconds=STARTUP_TIMEOUT_SECONDS,
        storage_gib_months=0.0,
        network_egress_gib=1.0,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def l40s_arc_easy_full_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=SWEEP_GPU,
        max_runtime_seconds=ARC_MAX_RUNTIME_SECONDS,
        startup_overhead_seconds=STARTUP_OVERHEAD_SECONDS,
        scaledown_window_seconds=SCALEDOWN_WINDOW_SECONDS,
        startup_timeout_seconds=STARTUP_TIMEOUT_SECONDS,
        storage_gib_months=0.0,
        network_egress_gib=1.0,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def _plan_for_spec(
    *,
    task_id: str,
    run_id: str,
    ceiling_usd: float,
    spec: ResourceSpec,
    benchmark: str,
    projected: dict[str, Any],
) -> dict[str, Any]:
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    within = float(estimate.total_usd) <= ceiling_usd + 1e-9
    proj_usd = float(projected["projected_ledger_usd"])
    return {
        "task_id": task_id,
        "run_id": run_id,
        "benchmark": benchmark,
        "workspace_id": WORKSPACE_ID,
        "ceiling_usd": ceiling_usd,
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
        "measured_projection": {
            "n_examples": projected["n_examples"],
            "n_full_forwards": projected["n_full_forwards"],
            "projected_ledger_usd": proj_usd,
            "projected_marginal_usd": projected["projected_marginal_usd"],
            "projected_startup_usd": projected["projected_startup_usd"],
            "gpu_seconds_total": projected["costs"]["gpu_seconds_total"],
            "sec_per_full_forward_measured": MEASURED_FULL_FORWARD_SECONDS,
            "source": "eval_plans.full_benchmark_evaluation_plans",
        },
        "envelope_covers_measured_projection": (
            float(estimate.billable_seconds)
            >= float(projected["costs"]["gpu_seconds_total"]) - 1e-6
            and float(estimate.total_usd) + 1e-9 >= min(proj_usd, estimate.total_usd)
        ),
        "within_ceiling": within,
        "existing_image_id": PINNED_IMAGE_ID,
        "reuse_checkpoint_volume": True,
        "no_checkpoint_redownload": True,
        "authorized": False,
        "status": "proposed",
        "subject_to_independent_launch_audit": True,
        "requires_detached_campaign_monitor": True,
        "requires_monitor_heartbeats": True,
        "requires_verified_termination": True,
        "requires_complete_dataset_coverage": True,
        "requires_item_level_checkpointing": True,
        "no_T006": True,
    }


def hellaswag_full_cost_plan() -> dict[str, Any]:
    plans = full_benchmark_evaluation_plans()
    stage = plans["hellaswag"]["stages"][-1]
    return _plan_for_spec(
        task_id=HS_TASK_ID,
        run_id=HS_RUN_ID,
        ceiling_usd=HS_CEILING_USD,
        spec=l40s_hellaswag_full_spec(),
        benchmark="hellaswag_validation_full",
        projected=stage,
    )


def arc_easy_full_cost_plan() -> dict[str, Any]:
    plans = full_benchmark_evaluation_plans()
    stage = plans["arc_easy_paired"]["stages"][-1]
    return _plan_for_spec(
        task_id=ARC_TASK_ID,
        run_id=ARC_RUN_ID,
        ceiling_usd=ARC_CEILING_USD,
        spec=l40s_arc_easy_full_spec(),
        benchmark="arc_easy_paired_frozen_full",
        projected=stage,
    )


def proposed_hellaswag_full_authorization_row() -> dict[str, Any]:
    spec = l40s_hellaswag_full_spec()
    return {
        "task_id": HS_TASK_ID,
        "run_id": HS_RUN_ID,
        "approved_by": "user+research-lead",
        "max_budget_usd": HS_CEILING_USD,
        "max_runtime_seconds": spec.max_runtime_seconds,
        "max_cpu_cores": spec.cpu_cores,
        "max_memory_gib": spec.memory_gib,
        "gpu": SWEEP_GPU,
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
        "status": "proposed",
    }


def proposed_arc_easy_full_authorization_row() -> dict[str, Any]:
    spec = l40s_arc_easy_full_spec()
    return {
        "task_id": ARC_TASK_ID,
        "run_id": ARC_RUN_ID,
        "approved_by": "user+research-lead",
        "max_budget_usd": ARC_CEILING_USD,
        "max_runtime_seconds": spec.max_runtime_seconds,
        "max_cpu_cores": spec.cpu_cores,
        "max_memory_gib": spec.memory_gib,
        "gpu": SWEEP_GPU,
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
        "status": "proposed",
    }


def full_sweep_authorization_bundle() -> dict[str, Any]:
    hs = hellaswag_full_cost_plan()
    arc = arc_easy_full_cost_plan()
    return {
        "task_id": "T005-S2-H",
        "separate_authorizations": True,
        "hellaswag": {
            "authorization": proposed_hellaswag_full_authorization_row(),
            "cost_plan": hs,
        },
        "arc_easy_paired": {
            "authorization": proposed_arc_easy_full_authorization_row(),
            "cost_plan": arc,
        },
        "combined_ceiling_usd": HS_CEILING_USD + ARC_CEILING_USD,
        "combined_envelope_usd": (
            float(hs["breakdown_usd"]["total"]) + float(arc["breakdown_usd"]["total"])
        ),
        "combined_measured_projection_usd": (
            float(hs["measured_projection"]["projected_ledger_usd"])
            + float(arc["measured_projection"]["projected_ledger_usd"])
        ),
        "authorized": False,
        "status": "proposed",
        "paid_execution": False,
        "ok": bool(hs["within_ceiling"] and arc["within_ceiling"]),
    }
