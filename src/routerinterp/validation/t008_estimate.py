"""T008 instrumentation-validation resource estimate (T008-A-R2).

Recalculated for five routing-stability repeats and documented suite subsets.
Prepare-only; no paid launch.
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
    suite_sample_sizes,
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
    sizes = suite_sample_sizes()
    # Per prompt executable cell:
    # hooked vs original: unhooked + original + causal A = 3
    # identity pool extras: original + causal A = 2
    # clamp-to-self: A+C = 2; replay-to-self: A+D = 2
    # A–D pack = 4; reinjection original = 1
    per_prompt_non_stability = 3 + 2 + 2 + 2 + 4 + 1
    per_prompt_stability = N_REPEATS_ROUTING_STABILITY
    per_prompt_identity = per_prompt_non_stability + per_prompt_stability
    identity_forwards = n_prompts * per_prompt_non_stability
    stability_forwards = n_prompts * per_prompt_stability
    positive_control = int(sizes["positive_control"]["total_forwards"])
    prefix = int(sizes["prefix_cache_validation"]["total_forwards"])
    throughput = int(sizes["throughput_memory"]["total_forwards"])
    base = (
        identity_forwards
        + stability_forwards
        + positive_control
        + prefix
        + throughput
    )
    instrumented = base * 1.15
    return {
        "n_prompts": n_prompts,
        "per_prompt_non_stability_forwards": per_prompt_non_stability,
        "per_prompt_stability_forwards": per_prompt_stability,
        "per_prompt_identity_forwards": per_prompt_identity,
        "identity_forwards": identity_forwards,
        "stability_forwards": stability_forwards,
        "stability_extra_forwards": n_prompts * max(0, per_prompt_stability - 1),
        "positive_control_forwards": positive_control,
        "prefix_cache_forwards": prefix,
        "throughput_forwards": throughput,
        "base_total": base,
        "instrumentation_overhead_factor": 1.15,
        "instrumented_total": instrumented,
        "sec_per_full_forward_measured": MEASURED_FULL_FORWARD_SECONDS,
        "suite_sample_sizes": sizes,
        "routing_stability_repeats": N_REPEATS_ROUTING_STABILITY,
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
            "routing_stability_repeats": N_REPEATS_ROUTING_STABILITY,
            "suite_sample_sizes": suite_sample_sizes(),
            "workload": workload,
            "bottom_up_estimate_usd": bottom_up,
            "catalog_sha256_verified_before_scoring": True,
            "observed_repeat_floor": True,
            "identity_exact_zero_gate_preserved": True,
            "independent_watchdog": True,
            "termination_verification_on_exceptions": True,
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
        "prepare_task_id": "T008-A-R2",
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
        "paid_launch_in_t008_a_r2": False,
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
