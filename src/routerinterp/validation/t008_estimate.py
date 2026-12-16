"""T008 instrumentation-validation resource estimate (T008-A-R1).

Recalculated for the actual 32-prompt workload. Prepare-only; no paid launch.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.fidelity.eval_plans import MEASURED_FULL_FORWARD_SECONDS
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.compute_cost import load_pricing
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec
from routerinterp.validation.t008_preregistration import (
    COMPLETED_RECURRENCES_SET,
    N_PROMPTS,
    N_REPEATS_ROUTING_STABILITY,
    SEQUENCE_LENGTHS,
)

WORKSPACE_ID = "ronithworks"
CAMPAIGN_CEILING_USD = 8.0
TASK_ID = "T008"
GPU = "L40S"
PINNED_IMAGE_ID = PINNED_EXISTING_IMAGE_ID
PINNED_TORCH_CUDA = "2.6.0+cu124"

CPU_PREFLIGHT_RUN_ID = "T008-cpu-preflight"
CPU_PREFLIGHT_CEILING_USD = 0.15

GPU_RUN_ID = "T008-l40s-instrumentation-validation"
GPU_CEILING_USD = 7.50

STARTUP_SECONDS = 300.0


def workload_forward_counts(*, n_prompts: int = N_PROMPTS) -> dict[str, Any]:
    """Count full forwards for the preregistered 32-prompt campaign."""
    # Per prompt: hooked+unhooked originals (~3), causal A (1), stability repeats,
    # clamp/replay (~3), A–D pack (4), reinjection (1) ≈ 3+1+3+3+4+1 = 15
    per_prompt_identity = 15
    identity_forwards = n_prompts * per_prompt_identity
    # Stability repeats beyond the first original forward already counted above.
    stability_extra = n_prompts * max(0, N_REPEATS_ROUTING_STABILITY - 1)
    # Positive control A–D + zero-bias A–D + 4 random B ≈ 4+4+4 = 12
    positive_control = 12
    # Prefix-cache: 4 lengths × 3 recurrence boundaries × 2 kinds × ~2 (cached+uncached)
    prefix = len(SEQUENCE_LENGTHS) * len(COMPLETED_RECURRENCES_SET) * 2 * 2
    # Throughput timed hooked+unhooked
    throughput = 6
    base = identity_forwards + stability_extra + positive_control + prefix + throughput
    instrumented = base * 1.15
    return {
        "n_prompts": n_prompts,
        "per_prompt_identity_forwards": per_prompt_identity,
        "identity_forwards": identity_forwards,
        "stability_extra_forwards": stability_extra,
        "positive_control_forwards": positive_control,
        "prefix_cache_forwards": prefix,
        "throughput_forwards": throughput,
        "base_total": base,
        "instrumentation_overhead_factor": 1.15,
        "instrumented_total": instrumented,
        "sec_per_full_forward_measured": MEASURED_FULL_FORWARD_SECONDS,
    }


def workload_runtime_seconds(*, n_prompts: int = N_PROMPTS) -> dict[str, Any]:
    counts = workload_forward_counts(n_prompts=n_prompts)
    marginal = float(counts["instrumented_total"]) * MEASURED_FULL_FORWARD_SECONDS
    billable = marginal + STARTUP_SECONDS
    # Memory: single BF16 allocation + activation headroom on L40S 48 GiB.
    peak_param_gib = 8_783_251_968 * 2 / (1024**3)
    return {
        **counts,
        "startup_seconds": STARTUP_SECONDS,
        "marginal_gpu_seconds": marginal,
        "billable_seconds": billable,
        "peak_parameter_memory_gib": peak_param_gib,
        "gpu_memory_gib": 48.0,
        "single_allocation_required": True,
        "intervention_batching_enabled": False,
    }


def recommended_gpu_max_runtime_seconds() -> float:
    rt = workload_runtime_seconds()
    # 2× headroom over billable estimate, minimum 3600s for 32-prompt suite.
    return max(3600.0, float(rt["billable_seconds"]) * 2.0)


GPU_MAX_RUNTIME_SECONDS = recommended_gpu_max_runtime_seconds()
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
    workload = workload_runtime_seconds()
    pricing = load_pricing()
    billable = float(workload["billable_seconds"])
    # Cross-check ResourceSpec estimate against measured-forward bottom-up.
    bottom_up = (
        billable * float(pricing["gpu_usd_per_sec"]["L40S"])
        + billable * 8.0 * float(pricing["cpu_usd_per_core_per_sec"])
        + billable * 48.0 * float(pricing["memory_usd_per_gib_per_sec"])
    )
    return _plan(
        run_id=GPU_RUN_ID,
        ceiling=GPU_CEILING_USD,
        spec=l40s_t008_spec(),
        scope="instrumentation_validation_32_prompt_campaign",
        extra={
            "sequence_lengths": list(SEQUENCE_LENGTHS),
            "completed_recurrences": list(COMPLETED_RECURRENCES_SET),
            "n_prompts": N_PROMPTS,
            "prompts_per_bin": 8,
            "workload": workload,
            "bottom_up_estimate_usd": bottom_up,
            "intervention_batching": False,
            "cpu_fixture_allowance": False,
            "no_sealed_dataset": True,
            "no_affect_direction_estimation": True,
            "no_H1_H3_hypothesis_tests": True,
            "no_T009": True,
            "requires_prior_cpu_preflight_ok": True,
            "detached_modal": True,
            "genuinely_detached_r4_pattern": True,
            "durable_per_prompt_checkpoints": True,
            "stop_on_mandatory_gate_failure": True,
            "termination_verification_required": True,
        },
    )


def campaign_cost_plan() -> dict[str, Any]:
    cpu = cpu_preflight_cost_plan()
    gpu = gpu_t008_cost_plan()
    total = float(cpu["estimate_usd"]) + float(gpu["estimate_usd"])
    bottom_up = float(gpu.get("bottom_up_estimate_usd") or 0.0)
    combined_bottom = float(cpu["estimate_usd"]) + bottom_up
    return {
        "task_id": TASK_ID,
        "prepare_task_id": "T008-A-R1",
        "campaign_ceiling_usd": CAMPAIGN_CEILING_USD,
        "cpu_preflight": cpu,
        "gpu": gpu,
        "combined_estimate_usd": total,
        "combined_bottom_up_usd": combined_bottom,
        "within_campaign_ceiling": (
            max(total, combined_bottom) <= CAMPAIGN_CEILING_USD + 1e-9
        ),
        "requires_expenditure_approval": True,
        "paid_launch_in_t008_a": False,
        "paid_launch_in_t008_a_r1": False,
        "ledger_note": (
            "Authorization ledger consumption is not Modal billed expenditure."
        ),
        "intervention_batching_enabled": False,
        "workload_n_prompts": N_PROMPTS,
        "ok": (
            bool(cpu["within_ceiling"])
            and bool(gpu["within_ceiling"])
            and max(total, combined_bottom) <= CAMPAIGN_CEILING_USD + 1e-9
        ),
    }
