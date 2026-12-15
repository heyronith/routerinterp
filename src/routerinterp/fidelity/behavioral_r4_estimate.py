"""ITR-01-R4 full Path-C behavioral revalidation cost envelope (≤$10)."""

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
CAMPAIGN_CEILING_USD = 10.0
TASK_ID = "ITR-01-R4"
GPU = "L40S"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID
PINNED_TORCH_CUDA = "2.6.0+cu124"

CPU_PREFLIGHT_RUN_ID = "ITR-01-R4-cpu-preflight"
CPU_PREFLIGHT_CEILING_USD = 0.15

GPU_RUN_ID = "ITR-01-R4-l40s-path-c-full-behavioral"
GPU_CEILING_USD = 9.85

# One L40S sequential HS→ARC container. Measured walls ≈6771+3299s plus
# checkpoint commit overhead; 12300s leaves ~30min headroom under $9.85.
GPU_MAX_RUNTIME_SECONDS = 12300.0
ORCHESTRATOR_TIMEOUT_SECONDS = GPU_MAX_RUNTIME_SECONDS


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


def l40s_full_behavioral_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=GPU,
        max_runtime_seconds=GPU_MAX_RUNTIME_SECONDS,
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
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    body: dict[str, Any] = {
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
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "no_stock_xllm_install": True,
        "no_differential_rerun": True,
        "no_automatic_retries": True,
        "no_threshold_relaxation": True,
        "no_T006": True,
        "detached_execution": True,
        "durable_checkpoints": True,
        "verified_termination_required": True,
    }
    if extra:
        body.update(extra)
    return body


def cpu_preflight_cost_plan() -> dict[str, Any]:
    return _plan(
        run_id=CPU_PREFLIGHT_RUN_ID,
        ceiling=CPU_PREFLIGHT_CEILING_USD,
        spec=cpu_preflight_spec(),
        scope="cpu_only_remote_preflight",
    )


def gpu_full_behavioral_cost_plan() -> dict[str, Any]:
    plans = full_benchmark_evaluation_plans()
    hs = plans["hellaswag"]["stages"][-1]
    arc = plans["arc_easy_paired"]["stages"][-1]
    measured = (
        float(hs["projected_ledger_usd"]) + float(arc["projected_ledger_usd"])
    )
    # Single-container measured projection: drop one fixed startup from the sum.
    measured_single = measured - float(hs["projected_startup_usd"])
    return _plan(
        run_id=GPU_RUN_ID,
        ceiling=GPU_CEILING_USD,
        spec=l40s_full_behavioral_spec(),
        scope="path_c_full_hellaswag_and_arc_easy_paired",
        extra={
            "orchestrator_timeout_seconds": ORCHESTRATOR_TIMEOUT_SECONDS,
            "sec_per_full_forward_measured": MEASURED_FULL_FORWARD_SECONDS,
            "measured_projection_usd_separate_startups": measured,
            "measured_projection_usd_single_container": measured_single,
            "n_hellaswag": int(hs["n_examples"]),
            "n_arc_easy": int(arc["n_examples"]),
            "envelope_covers_measured_single_container": (
                float(estimate_cost(l40s_full_behavioral_spec()).total_usd)
                + 1e-9
                >= measured_single
            ),
        },
    )


def campaign_cost_plan() -> dict[str, Any]:
    cpu = cpu_preflight_cost_plan()
    gpu = gpu_full_behavioral_cost_plan()
    total = float(cpu["breakdown_usd"]["total"]) + float(gpu["breakdown_usd"]["total"])
    auth_sum = CPU_PREFLIGHT_CEILING_USD + GPU_CEILING_USD
    within = total <= CAMPAIGN_CEILING_USD + 1e-9
    ceilings_ok = auth_sum <= CAMPAIGN_CEILING_USD + 1e-9
    return {
        "task_id": TASK_ID,
        "campaign_ceiling_usd": CAMPAIGN_CEILING_USD,
        "authorization_ceilings_usd": {
            "cpu_preflight": CPU_PREFLIGHT_CEILING_USD,
            "gpu_full_behavioral": GPU_CEILING_USD,
            "sum": auth_sum,
        },
        "cpu_preflight": cpu,
        "gpu_full_behavioral": gpu,
        "sum_estimates_usd": total,
        "within_campaign_ceiling": within and ceilings_ok,
        "stop_for_expenditure_approval_if_over": True,
        "requires_expenditure_approval": not (within and ceilings_ok),
        "ok": bool(cpu["within_ceiling"])
        and bool(gpu["within_ceiling"])
        and within
        and ceilings_ok,
    }


def authorization_rows(*, status: str = "proposed") -> list[dict[str, Any]]:
    cpu = cpu_preflight_spec()
    gpu = l40s_full_behavioral_spec()
    return [
        {
            "task_id": TASK_ID,
            "run_id": CPU_PREFLIGHT_RUN_ID,
            "approved_by": "user+research-lead",
            "max_budget_usd": CPU_PREFLIGHT_CEILING_USD,
            "max_runtime_seconds": cpu.max_runtime_seconds,
            "max_cpu_cores": cpu.cpu_cores,
            "max_memory_gib": cpu.memory_gib,
            "max_containers": 1,
            "min_containers": 0,
            "retries": 0,
            "scaledown_window_seconds": cpu.scaledown_window_seconds,
            "startup_timeout_seconds": cpu.startup_timeout_seconds,
            "startup_overhead_seconds": cpu.startup_overhead_seconds,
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
            "max_runtime_seconds": gpu.max_runtime_seconds,
            "max_cpu_cores": gpu.cpu_cores,
            "max_memory_gib": gpu.memory_gib,
            "gpu": GPU,
            "max_containers": 1,
            "min_containers": 0,
            "retries": 0,
            "scaledown_window_seconds": gpu.scaledown_window_seconds,
            "startup_timeout_seconds": gpu.startup_timeout_seconds,
            "startup_overhead_seconds": gpu.startup_overhead_seconds,
            "storage_gib_months": 0.0,
            "network_egress_gib": 0.5,
            "expires_at": "2026-12-31T23:59:59+00:00",
            "workspace_id": WORKSPACE_ID,
            "status": status,
        },
    ]
