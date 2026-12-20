"""Workload-specific cost estimates from operation counts and priors."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_r2.spec import (
    ANALYSIS_ITERATIONS,
    COST_MODEL_VERSION,
    CPU_CORES,
    CPU_TIMEOUT_SECONDS,
    GPU_TIMEOUT_SECONDS,
    MISSING_CONTRASTS,
    N_PERMUTATIONS_MIN,
    RUNTIME_TIMEOUT_FRACTION_MAX,
)

# Prior measured performance anchors (T011-R1 / T012; seconds)
PRIOR_SECONDS_PER_NESTED_CONTRAST_ITER = 45.0  # probe+tfidf+bow+direction+boot
PRIOR_SECONDS_PER_PERM_REFIT = 12.0  # residualizer+nested per permute
PRIOR_GPU_SECONDS_PER_PROMPT_DOSE = 8.0  # Path-C forward A-D pack estimate
PRIOR_CPU_CORE_HOUR_USD = 0.10  # Modal CPU planning rate (approx)
PRIOR_GPU_L40S_HOUR_USD = 1.10  # Modal L40S planning rate (approx)


def operation_counts(
    *,
    n_contrasts: int | None = None,
    n_iterations: int | None = None,
    n_permutations: int = N_PERMUTATIONS_MIN,
    n_prompts_p2f1: int = 8,
    n_doses_p2f1: int = 3,
    n_controls_p2f1: int = 32,
) -> dict[str, Any]:
    n_contrasts = int(
        n_contrasts if n_contrasts is not None else len(MISSING_CONTRASTS)
    )
    n_iterations = int(
        n_iterations if n_iterations is not None else len(ANALYSIS_ITERATIONS)
    )
    nested_units = n_contrasts * n_iterations
    perm_units = nested_units * n_permutations
    gpu_forward_units = n_prompts_p2f1 * n_doses_p2f1 * (1 + n_controls_p2f1)
    return {
        "n_contrasts": n_contrasts,
        "n_iterations": n_iterations,
        "n_permutations": n_permutations,
        "nested_contrast_iter_units": nested_units,
        "permutation_refit_units": perm_units,
        "gpu_forward_units": gpu_forward_units,
        "version": COST_MODEL_VERSION,
    }


def estimate_cpu_analysis_cost(counts: dict[str, Any] | None = None) -> dict[str, Any]:
    c = counts or operation_counts()
    nested_s = c["nested_contrast_iter_units"] * PRIOR_SECONDS_PER_NESTED_CONTRAST_ITER
    perm_s = c["permutation_refit_units"] * PRIOR_SECONDS_PER_PERM_REFIT
    # Parallelism across CPU_CORES (conservative 60% efficiency)
    wall_s = (nested_s + perm_s) / max(CPU_CORES * 0.6, 1.0)
    core_hours = (nested_s + perm_s) / 3600.0
    usd = core_hours * PRIOR_CPU_CORE_HOUR_USD
    return {
        "ok": True,
        "workload": "cpu_representation_analysis",
        "counts": c,
        "projected_compute_seconds": nested_s + perm_s,
        "projected_wall_seconds": wall_s,
        "projected_usd": round(usd, 2),
        "timeout_seconds": CPU_TIMEOUT_SECONDS,
        "fraction_of_timeout": wall_s / CPU_TIMEOUT_SECONDS,
        "within_50pct_timeout": wall_s
        <= CPU_TIMEOUT_SECONDS * RUNTIME_TIMEOUT_FRACTION_MAX,
        "priors": {
            "seconds_per_nested_contrast_iter": PRIOR_SECONDS_PER_NESTED_CONTRAST_ITER,
            "seconds_per_perm_refit": PRIOR_SECONDS_PER_PERM_REFIT,
            "cpu_core_hour_usd": PRIOR_CPU_CORE_HOUR_USD,
        },
        "note": (
            "Estimate only; full-size target-hardware benchmark "
            "required before production"
        ),
        "fixed_43_usd_not_assumed": True,
    }


def estimate_gpu_engineering_cost(
    counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    c = counts or operation_counts()
    gpu_s = c["gpu_forward_units"] * PRIOR_GPU_SECONDS_PER_PROMPT_DOSE
    hours = gpu_s / 3600.0
    usd = hours * PRIOR_GPU_L40S_HOUR_USD
    return {
        "ok": True,
        "workload": "gpu_engineering_validation",
        "counts": c,
        "projected_wall_seconds": gpu_s,
        "projected_usd": round(usd, 2),
        "timeout_seconds": GPU_TIMEOUT_SECONDS,
        "fraction_of_timeout": gpu_s / GPU_TIMEOUT_SECONDS,
        "within_50pct_timeout": gpu_s
        <= GPU_TIMEOUT_SECONDS * RUNTIME_TIMEOUT_FRACTION_MAX,
        "priors": {
            "seconds_per_prompt_dose": PRIOR_GPU_SECONDS_PER_PROMPT_DOSE,
            "l40s_hour_usd": PRIOR_GPU_L40S_HOUR_USD,
        },
        "fixed_43_usd_not_assumed": True,
    }


def estimate_hardware_benchmark_cost() -> dict[str, Any]:
    # Small calibration subset: 2 contrasts × 2 iters × 8 perms + 2 GPU prompts
    cpu_s = (
        2 * 2 * PRIOR_SECONDS_PER_NESTED_CONTRAST_ITER
        + 2 * 2 * 8 * PRIOR_SECONDS_PER_PERM_REFIT
    )
    gpu_s = 2 * 3 * PRIOR_GPU_SECONDS_PER_PROMPT_DOSE
    wall = cpu_s / max(CPU_CORES * 0.6, 1.0) + gpu_s
    usd = (cpu_s / 3600.0) * PRIOR_CPU_CORE_HOUR_USD + (
        gpu_s / 3600.0
    ) * PRIOR_GPU_L40S_HOUR_USD
    return {
        "ok": True,
        "workload": "target_hardware_benchmark",
        "projected_wall_seconds": wall,
        "projected_usd": round(usd, 2),
        "purpose": "measure seconds/unit on target hardware before production",
        "gate": "F8_i_full_size_benchmark_before_production",
        "fixed_43_usd_not_assumed": True,
    }


def resource_envelopes_derived() -> dict[str, Any]:
    cpu = estimate_cpu_analysis_cost()
    gpu = estimate_gpu_engineering_cost()
    bench = estimate_hardware_benchmark_cost()
    return {
        "ok": True,
        "cost_model_version": COST_MODEL_VERSION,
        "cpu_representation_analysis_usd": cpu["projected_usd"],
        "hardware_benchmark_usd": bench["projected_usd"],
        "gpu_engineering_validation_usd": gpu["projected_usd"],
        "total_derived_usd": round(
            cpu["projected_usd"] + gpu["projected_usd"] + bench["projected_usd"], 2
        ),
        "cpu_detail": cpu,
        "gpu_detail": gpu,
        "benchmark_detail": bench,
        "batch_size": 1,
        "batch_invariance_demonstrated": False,
        "paid_execution_authorized": False,
        "fixed_43_usd_not_assumed": True,
        "separate_justifications": True,
        "do_not_repeat_t012_calibration": True,
    }
