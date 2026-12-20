"""Workload-derived cost estimates (IPR-03-R3). Fixed $6.25 / $43 not assumed."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_r2.spec import (
    CPU_CORES,
    CPU_TIMEOUT_SECONDS,
    GPU_TIMEOUT_SECONDS,
    RUNTIME_TIMEOUT_FRACTION_MAX,
)
from routerinterp.representations.ipr03_r3.spec import REQUIRED_CONTRASTS
from routerinterp.representations.t011_r1.spec import N_BOOTSTRAP, N_PERMUTATIONS

COST_MODEL_VERSION = "ipr03-r3-ops-v1"

# Anchors from audit bench (will be replaced by target-hardware benchmark entry)
PRIOR_SECONDS_PER_NESTED_CONTRAST_ITER = (
    1200.0  # audit: did not finish in 1200s at n=240
)
PRIOR_SECONDS_PER_PERM_REFIT = 1.24  # audit measured
PRIOR_GPU_SECONDS_PER_FORWARD = 8.0
PRIOR_CPU_CORE_HOUR_USD = 0.10
PRIOR_GPU_L40S_HOUR_USD = 1.10


def operation_counts(
    *,
    n_contrasts: int | None = None,
    n_iterations: int = 7,
    n_permutations: int = N_PERMUTATIONS,
    n_bootstrap: int = N_BOOTSTRAP,
    n_prompts_p2f1: int = 8,
    n_doses_p2f1: int = 3,
    n_controls_p2f1: int = 32,
) -> dict[str, Any]:
    n_contrasts = int(
        n_contrasts if n_contrasts is not None else len(REQUIRED_CONTRASTS)
    )
    nested_units = n_contrasts * n_iterations
    perm_units = nested_units * n_permutations
    # A-D: 4 conditions per (prompt, dose, direction)
    gpu_forward_units = n_prompts_p2f1 * n_doses_p2f1 * (1 + n_controls_p2f1) * 4
    return {
        "n_contrasts": n_contrasts,
        "n_iterations": n_iterations,
        "n_permutations": n_permutations,
        "n_bootstrap": n_bootstrap,
        "nested_contrast_iter_units": nested_units,
        "permutation_refit_units": perm_units,
        "gpu_forward_units": gpu_forward_units,
        "abcd_conditions_per_forward_pack": 4,
        "version": COST_MODEL_VERSION,
    }


def estimate_cpu_analysis_cost_for_workload(
    *,
    n_contrasts: int,
    n_iterations: int,
    n_permutations: int,
    n_bootstrap: int,
    n_records: int,
    measured_seconds_per_nested_unit: float | None = None,
    measured_seconds_per_perm: float | None = None,
    parallel_workers: int = 1,
) -> dict[str, Any]:
    """Project from submitted workload + measured rates (B3/B4).

    Parallelism credit applies only when ``parallel_workers > 1`` and the
    pipeline actually uses a worker pool. No silent 8×0.6 assumption.
    """
    nested_rate = float(
        measured_seconds_per_nested_unit
        if measured_seconds_per_nested_unit is not None
        else PRIOR_SECONDS_PER_NESTED_CONTRAST_ITER
    )
    perm_rate = float(
        measured_seconds_per_perm
        if measured_seconds_per_perm is not None
        else PRIOR_SECONDS_PER_PERM_REFIT
    )
    # Scale nested rate roughly with n_records / 240 (audit n)
    scale = max(n_records, 1) / 240.0
    nested_s = n_contrasts * n_iterations * nested_rate * scale
    perm_s = n_contrasts * n_iterations * n_permutations * perm_rate * scale
    # Bootstrap cost folded into nested_rate for production pins
    _ = n_bootstrap
    workers = max(1, int(parallel_workers))
    # Efficiency discount only when genuine multi-worker execution is requested
    eff = 0.85 if workers > 1 else 1.0
    wall_s = (nested_s + perm_s) / max(workers * eff, 1.0)
    usd = ((nested_s + perm_s) / 3600.0) * PRIOR_CPU_CORE_HOUR_USD
    return {
        "ok": True,
        "workload": "cpu_representation_analysis",
        "projected_compute_seconds": nested_s + perm_s,
        "projected_wall_seconds": wall_s,
        "projected_usd": round(usd, 2),
        "timeout_seconds": CPU_TIMEOUT_SECONDS,
        "fraction_of_timeout": wall_s / CPU_TIMEOUT_SECONDS,
        "within_50pct_timeout": wall_s
        <= CPU_TIMEOUT_SECONDS * RUNTIME_TIMEOUT_FRACTION_MAX,
        "n_contrasts": n_contrasts,
        "n_iterations": n_iterations,
        "n_permutations": n_permutations,
        "n_bootstrap": n_bootstrap,
        "n_records": n_records,
        "parallel_workers": workers,
        "parallelism_efficiency": eff,
        "requires_target_hardware_benchmark": measured_seconds_per_nested_unit is None,
        "fixed_6_25_usd_not_assumed": True,
        "fixed_43_usd_not_assumed": True,
    }


def estimate_cpu_analysis_cost(counts: dict[str, Any] | None = None) -> dict[str, Any]:
    c = counts or operation_counts()
    return estimate_cpu_analysis_cost_for_workload(
        n_contrasts=c["n_contrasts"],
        n_iterations=c["n_iterations"],
        n_permutations=c["n_permutations"],
        n_bootstrap=c["n_bootstrap"],
        n_records=240,
    )


def estimate_gpu_engineering_cost(
    counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    c = counts or operation_counts()
    gpu_s = c["gpu_forward_units"] * PRIOR_GPU_SECONDS_PER_FORWARD
    # Chunk so each chunk ≤ 50% of timeout
    max_chunk = GPU_TIMEOUT_SECONDS * RUNTIME_TIMEOUT_FRACTION_MAX
    n_chunks = int(max(1, -(-int(gpu_s) // int(max_chunk))))  # ceil
    usd = (gpu_s / 3600.0) * PRIOR_GPU_L40S_HOUR_USD
    return {
        "ok": True,
        "workload": "gpu_engineering_validation",
        "projected_wall_seconds": gpu_s,
        "projected_usd": round(usd, 2),
        "timeout_seconds": GPU_TIMEOUT_SECONDS,
        "fraction_of_timeout": gpu_s / GPU_TIMEOUT_SECONDS,
        "within_50pct_timeout": gpu_s <= max_chunk,
        "required_chunks_for_50pct_gate": n_chunks,
        "fixed_6_25_usd_not_assumed": True,
        "fixed_43_usd_not_assumed": True,
    }


def estimate_hardware_benchmark_cost() -> dict[str, Any]:
    # Bounded benchmark: 2 contrasts × 2 iters × 8 perms + 2 GPU prompt packs
    cpu_s = 2 * 2 * 30.0 + 2 * 2 * 8 * PRIOR_SECONDS_PER_PERM_REFIT
    gpu_s = 2 * 3 * 4 * PRIOR_GPU_SECONDS_PER_FORWARD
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
        "executable_entry_points": [
            "modal_jobs/ipr03_r3_cpu_benchmark.py",
            "modal_jobs/ipr03_r3_gpu_benchmark.py",
        ],
        "paid_execution_authorized": False,
        "fixed_6_25_usd_not_assumed": True,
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
        "chunking_required": not gpu.get("within_50pct_timeout", False),
        "paid_execution_authorized": False,
        "fixed_6_25_usd_not_assumed": True,
        "fixed_43_usd_not_assumed": True,
        "separate_justifications": True,
        "do_not_repeat_t012_calibration": True,
    }
