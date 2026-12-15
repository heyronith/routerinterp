"""ITR-01-R3-A behavioral completion estimates (additional ≤$3 campaign)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
CAMPAIGN_CEILING_USD = 3.0
TASK_ID = "ITR-01-R3-A"

CPU_PREFLIGHT_RUN_ID = "ITR-01-R3-A-cpu-preflight"
CPU_PREFLIGHT_CEILING_USD = 0.15

GPU_RUN_ID = "ITR-01-R3-A-l40s-path-c-behavioral"
GPU_CEILING_USD = 2.85
GPU = "L40S"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID
PINNED_TORCH_CUDA = "2.6.0+cu124"


def cpu_preflight_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=2.0,
        memory_gib=8.0,
        gpu=None,
        max_runtime_seconds=300.0,
        startup_overhead_seconds=60.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=120.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def l40s_behavioral_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=GPU,
        max_runtime_seconds=2400.0,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def _plan(
    *,
    run_id: str,
    ceiling: float,
    spec: ResourceSpec,
    scope: str,
) -> dict[str, Any]:
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    return {
        "task_id": TASK_ID,
        "run_id": run_id,
        "workspace_id": WORKSPACE_ID,
        "gpu": spec.gpu,
        "existing_image_id": PINNED_IMAGE_ID,
        "resource_spec": spec.__dict__,
        "billable_seconds": estimate.billable_seconds,
        "aggregate_watchdog_seconds": watchdog,
        "breakdown_usd": {
            "gpu": estimate.gpu_usd,
            "cpu": estimate.cpu_usd,
            "memory": estimate.memory_usd,
            "storage": estimate.storage_usd,
            "network": estimate.network_usd,
            "total": estimate.total_usd,
        },
        "ceiling_usd": ceiling,
        "campaign_ceiling_usd": CAMPAIGN_CEILING_USD,
        "within_ceiling": float(estimate.total_usd) <= ceiling + 1e-9,
        "scope": scope,
        "no_stock_xllm_install": True,
        "no_differential_rerun": True,
        "no_automatic_retries": True,
        "no_full_benchmark_rerun": True,
        "no_threshold_relaxation": True,
        "no_T006": True,
        "detached_execution": True,
        "durable_checkpoints": True,
        "verified_termination_required": True,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
    }


def cpu_preflight_cost_plan() -> dict[str, Any]:
    return _plan(
        run_id=CPU_PREFLIGHT_RUN_ID,
        ceiling=CPU_PREFLIGHT_CEILING_USD,
        spec=cpu_preflight_spec(),
        scope="cpu_only_remote_preflight",
    )


def gpu_behavioral_cost_plan() -> dict[str, Any]:
    return _plan(
        run_id=GPU_RUN_ID,
        ceiling=GPU_CEILING_USD,
        spec=l40s_behavioral_spec(),
        scope="path_c_b1_behavioral_carryover",
    )


def campaign_cost_plan() -> dict[str, Any]:
    cpu = cpu_preflight_cost_plan()
    gpu = gpu_behavioral_cost_plan()
    total = float(cpu["breakdown_usd"]["total"]) + float(gpu["breakdown_usd"]["total"])
    return {
        "task_id": TASK_ID,
        "campaign_ceiling_usd": CAMPAIGN_CEILING_USD,
        "cpu_preflight": cpu,
        "gpu_behavioral": gpu,
        "sum_estimates_usd": total,
        "within_campaign_ceiling": total <= CAMPAIGN_CEILING_USD + 1e-9,
        "ok": bool(cpu["within_ceiling"])
        and bool(gpu["within_ceiling"])
        and total <= CAMPAIGN_CEILING_USD + 1e-9,
    }


def authorization_rows(*, status: str = "proposed") -> list[dict[str, Any]]:
    cpu_spec = cpu_preflight_spec()
    gpu_spec = l40s_behavioral_spec()
    return [
        {
            "task_id": TASK_ID,
            "run_id": CPU_PREFLIGHT_RUN_ID,
            "approved_by": "user+research-lead",
            "max_budget_usd": CPU_PREFLIGHT_CEILING_USD,
            "max_runtime_seconds": cpu_spec.max_runtime_seconds,
            "max_cpu_cores": cpu_spec.cpu_cores,
            "max_memory_gib": cpu_spec.memory_gib,
            "max_containers": 1,
            "min_containers": 0,
            "retries": 0,
            "scaledown_window_seconds": cpu_spec.scaledown_window_seconds,
            "startup_timeout_seconds": cpu_spec.startup_timeout_seconds,
            "startup_overhead_seconds": cpu_spec.startup_overhead_seconds,
            "storage_gib_months": 0.0,
            "network_egress_gib": 0.5,
            "expires_at": "2026-12-31T23:59:59+00:00",
            "workspace_id": WORKSPACE_ID,
            "status": status,
        },
        {
            "task_id": TASK_ID,
            "run_id": GPU_RUN_ID,
            "approved_by": "user+research-lead",
            "max_budget_usd": GPU_CEILING_USD,
            "max_runtime_seconds": gpu_spec.max_runtime_seconds,
            "max_cpu_cores": gpu_spec.cpu_cores,
            "max_memory_gib": gpu_spec.memory_gib,
            "gpu": GPU,
            "max_containers": 1,
            "min_containers": 0,
            "retries": 0,
            "scaledown_window_seconds": gpu_spec.scaledown_window_seconds,
            "startup_timeout_seconds": gpu_spec.startup_timeout_seconds,
            "startup_overhead_seconds": gpu_spec.startup_overhead_seconds,
            "storage_gib_months": 0.0,
            "network_egress_gib": 0.5,
            "expires_at": "2026-12-31T23:59:59+00:00",
            "workspace_id": WORKSPACE_ID,
            "status": status,
        },
    ]
