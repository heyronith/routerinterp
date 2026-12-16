"""T008 instrumentation-validation resource estimate (prepare only; $0).

Proposed campaign ceiling for research-lead approval. No paid launch in T008-A.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec

WORKSPACE_ID = "ronithworks"
CAMPAIGN_CEILING_USD = 5.0
TASK_ID = "T008"
GPU = "L40S"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID
PINNED_TORCH_CUDA = "2.6.0+cu124"

CPU_PREFLIGHT_RUN_ID = "T008-cpu-preflight"
CPU_PREFLIGHT_CEILING_USD = 0.15

GPU_RUN_ID = "T008-l40s-instrumentation-validation"
GPU_CEILING_USD = 4.50

GPU_MAX_RUNTIME_SECONDS = 2400.0
ORCHESTRATOR_TIMEOUT_SECONDS = GPU_MAX_RUNTIME_SECONDS

# Prefix-cache + hooked/unhooked + positive control across natural-text bins.
SEQUENCE_LENGTHS: tuple[int, ...] = (32, 64, 128, 256)
COMPLETED_RECURRENCES_SET: tuple[int, ...] = (2, 4, 6)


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


def l40s_t008_spec() -> ResourceSpec:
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
        "scope": scope,
        "ceiling_usd": ceiling,
        "estimate_usd": float(estimate.total_usd),
        "within_ceiling": float(estimate.total_usd) <= ceiling + 1e-9,
        "resource_spec": spec.__dict__,
        "watchdog_seconds": watchdog,
        "pinned_image_id": PINNED_IMAGE_ID,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "gpu": spec.gpu,
        "authorization_status": "proposed_pending_research_lead_approval",
        "paid_execution_authorized": False,
    }
    if extra:
        body.update(extra)
    return body


def cpu_preflight_cost_plan() -> dict[str, Any]:
    return _plan(
        run_id=CPU_PREFLIGHT_RUN_ID,
        ceiling=CPU_PREFLIGHT_CEILING_USD,
        spec=cpu_preflight_spec(),
        scope="cpu_preflight_pins_path_c_torch_fa_bf16",
    )


def gpu_t008_cost_plan() -> dict[str, Any]:
    return _plan(
        run_id=GPU_RUN_ID,
        ceiling=GPU_CEILING_USD,
        spec=l40s_t008_spec(),
        scope="instrumentation_validation_campaign",
        extra={
            "sequence_lengths": list(SEQUENCE_LENGTHS),
            "completed_recurrences": list(COMPLETED_RECURRENCES_SET),
            "intervention_batching": False,
            "cpu_fixture_allowance": False,
            "no_sealed_dataset": True,
            "no_affect_direction_estimation": True,
            "no_H1_H3_hypothesis_tests": True,
            "no_T009": True,
            "requires_prior_cpu_preflight_ok": True,
            "detached_modal": True,
            "durable_checkpoints": True,
            "termination_verification_required": True,
        },
    )


def campaign_cost_plan() -> dict[str, Any]:
    cpu = cpu_preflight_cost_plan()
    gpu = gpu_t008_cost_plan()
    total = float(cpu["estimate_usd"]) + float(gpu["estimate_usd"])
    return {
        "task_id": TASK_ID,
        "prepare_task_id": "T008-A",
        "campaign_ceiling_usd": CAMPAIGN_CEILING_USD,
        "cpu_preflight": cpu,
        "gpu": gpu,
        "combined_estimate_usd": total,
        "within_campaign_ceiling": total <= CAMPAIGN_CEILING_USD + 1e-9,
        "requires_expenditure_approval": True,
        "paid_launch_in_t008_a": False,
        "ledger_note": (
            "Authorization ledger consumption is not Modal billed expenditure."
        ),
        "intervention_batching_enabled": False,
        "ok": (
            bool(cpu["within_ceiling"])
            and bool(gpu["within_ceiling"])
            and total <= CAMPAIGN_CEILING_USD + 1e-9
        ),
    }
