"""Cost estimates tied to accepted benchmark measurements."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r4.benchmark import (
    CPU_HOURLY_USD,
    GPU_HOURLY_USD,
)
from routerinterp.representations.ipr03_r4.spec import (
    CPU_TIMEOUT_SECONDS,
    GPU_TIMEOUT_SECONDS,
    MIN_CONDITION_FORWARDS,
    N_ISOTROPIC_CONTROLS_P2F1,
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
)

GPU_MODEL_LOAD_SECONDS = 44.428648441
GPU_SECONDS_PER_FORWARD = {
    127: 0.6431364451250001,
    173: 0.7163550572500004,
    202: 0.7621863453750004,
}
CPU_BENCHMARK = Path(
    "execution_records/ipr_03_r4_2/lifecycle/cpu/"
    "IPR-03-R4.2-cpu-benchmark/retrieved/"
    "IPR-03-R4_2-cpu-benchmark-80b31767ed7a/benchmark.json"
)
CALIBRATION_RESULT = Path(
    "execution_records/ipr_03_r5_1/production_statistics_calibration.json"
)
CHECKPOINT_OVERHEAD_FRACTION = 0.10
PRODUCTION_UNITS = 105


def measured_gpu_engineering_cost(
    *,
    n_controls: int = N_ISOTROPIC_CONTROLS_P2F1,
    n_prompts: int = P2F1_MIN_PROMPTS,
    n_doses: int = P2F1_MIN_DOSES,
) -> dict[str, Any]:
    packs = int(n_prompts) * int(n_doses) * (1 + int(n_controls))
    forwards = packs * 4
    rate = max(GPU_SECONDS_PER_FORWARD.values())
    forward_seconds = forwards * rate
    chunk_limit = GPU_TIMEOUT_SECONDS * 0.5
    invocations = max(
        1, math.ceil((forward_seconds + GPU_MODEL_LOAD_SECONDS) / chunk_limit)
    )
    load_seconds = GPU_MODEL_LOAD_SECONDS * invocations
    checkpoint_seconds = CHECKPOINT_OVERHEAD_FRACTION * (forward_seconds + load_seconds)
    total = forward_seconds + load_seconds + checkpoint_seconds
    return {
        "ok": True,
        "workload": "gpu_engineering_validation",
        "source": "accepted IPR-03-R4.2-D GPU benchmark",
        "n_engineering_packs": packs,
        "gpu_forward_units": forwards,
        "required_condition_forwards": MIN_CONDITION_FORWARDS,
        "seconds_per_forward": rate,
        "measured_seconds_per_forward_by_sequence_length": GPU_SECONDS_PER_FORWARD,
        "model_load_seconds_per_invocation": GPU_MODEL_LOAD_SECONDS,
        "projected_invocations": invocations,
        "checkpoint_overhead_fraction": CHECKPOINT_OVERHEAD_FRACTION,
        "projected_wall_seconds": total,
        "projected_compute_seconds": total,
        "projected_usd": total / 3600.0 * GPU_HOURLY_USD,
        "timeout_seconds": GPU_TIMEOUT_SECONDS,
        "fraction_of_timeout": total / GPU_TIMEOUT_SECONDS,
        "within_50pct_timeout": total <= chunk_limit,
        "required_chunks_for_50pct_gate": invocations,
        "obsolete_prior_seconds_per_forward_used": False,
    }


def cpu_benchmark_components() -> dict[str, Any]:
    path = repo_root() / CPU_BENCHMARK
    if not path.is_file():
        raise PreflightError(f"accepted CPU benchmark missing: {CPU_BENCHMARK}")
    data = json.loads(path.read_text(encoding="utf-8"))
    nested = []
    for row in data.get("parallel_throughput") or []:
        for unit in row.get("unit_results") or []:
            if unit.get("computation") == "nested_logistic":
                nested.append(float(unit["seconds"]))
    complete = float(data["complete_nested_contrast"]["wall_seconds"])
    return {
        "complete_unit_seconds": complete,
        "complete_unit_bootstrap": int(data["n_bootstrap"]),
        "complete_unit_permutations": int(data["n_permutations"]),
        "nested_logistic_seconds": nested,
        "nested_logistic_max_seconds": max(nested) if nested else None,
        "input_load_seconds": float(data["input_load_overhead_seconds"]),
        "source": str(CPU_BENCHMARK),
    }


def load_calibration() -> dict[str, Any] | None:
    path = repo_root() / CALIBRATION_RESULT
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def cpu_component_estimate(
    *,
    n_bootstrap: int = 2000,
    n_permutations: int = 200,
    parallel_workers: int = 8,
) -> dict[str, Any]:
    components = cpu_benchmark_components()
    calibration = load_calibration()
    result: dict[str, Any] = {
        "workload": "cpu_statistical_analysis",
        "n_units": PRODUCTION_UNITS,
        "n_bootstrap": int(n_bootstrap),
        "n_permutations": int(n_permutations),
        "parallel_workers": int(parallel_workers),
        "benchmark_components": components,
        "complete_benchmark_duration_used_as_permutation_rate": False,
        "hourly_usd": CPU_HOURLY_USD,
        "timeout_seconds": CPU_TIMEOUT_SECONDS,
        "calibration_required": calibration is None,
        "calibration_result": str(CALIBRATION_RESULT),
    }
    if calibration is None:
        result.update(
            {
                "projected_wall_seconds": None,
                "projected_usd": None,
                "status": "pending_production_statistics_calibration",
                "limitation": (
                    "The accepted benchmark reports nested-logistic timings and "
                    "the duration of a complete unit at 32 bootstrap replicates "
                    "and 2 permutations. Bootstrap and permutation components were "
                    "not timed separately. Production duration is estimated after "
                    "the bounded component calibration."
                ),
            }
        )
        return result
    required = (
        "seconds_per_fixed_component",
        "seconds_per_bootstrap_replicate",
        "seconds_per_permutation",
    )
    missing = [key for key in required if calibration.get(key) is None]
    if missing:
        raise PreflightError(f"CPU calibration lacks component rates: {missing}")
    per_unit = (
        float(calibration["seconds_per_fixed_component"])
        + int(n_bootstrap) * float(calibration["seconds_per_bootstrap_replicate"])
        + int(n_permutations) * float(calibration["seconds_per_permutation"])
    )
    serial = PRODUCTION_UNITS * per_unit + components["input_load_seconds"]
    speedup = float(calibration.get("parallel_speedup") or 1.0)
    wall = serial / max(speedup, 1.0)
    result.update(
        {
            "seconds_per_unit": per_unit,
            "projected_wall_seconds": wall,
            "projected_usd": wall / 3600.0 * CPU_HOURLY_USD,
            "status": "estimated_from_component_calibration",
            "parallel_speedup": speedup,
        }
    )
    return result


def calibration_plan() -> dict[str, Any]:
    return {
        "stage": "cpu_production_statistics_calibration",
        "authorization": "separate authorization required",
        "paid_execution_authorized": False,
        "resource": {"cpu_cores": 8, "memory_gib": 32, "timeout_seconds": 1800},
        "components": [
            {
                "name": "fixed_component",
                "contents": [
                    "nested_logistic_probe",
                    "tfidf",
                    "bag_of_words",
                    "nested_direction",
                    "length_sensitivity",
                ],
                "bootstrap": 0,
                "permutations": 0,
            },
            {
                "name": "bootstrap",
                "replicate_counts": [32, 128],
                "purpose": "estimate seconds per bootstrap replicate",
            },
            {
                "name": "permutation",
                "permutation_counts": [2, 8],
                "purpose": "estimate seconds per permutation",
            },
        ],
        "contrast": "fear_versus_other_affect",
        "iteration": 0,
        "checkpointable": True,
        "checkpoint_identity": "campaign_id",
        "bounded": True,
        "production_targets": {"n_bootstrap": 2000, "n_permutations": 200},
        "proposed_ceiling_usd": 0.50,
        "command": (
            ".venv/bin/python modal_jobs/ipr03_r5_stages.py "
            "--stage cpu_production_statistics_calibration "
            "--campaign-id <campaign-id> --invocation-id <invocation-id> "
            "--reservation-usd 0.50"
        ),
    }
