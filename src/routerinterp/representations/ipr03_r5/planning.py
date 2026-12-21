"""Separate R5 stage definitions and resource envelopes from accepted benchmarks."""

from __future__ import annotations

import math
from typing import Any

from routerinterp.representations.ipr03_r1.spec import (
    ENVELOPE_CPU_ANALYSIS_USD,
    ENVELOPE_GPU_ENGINEERING_USD,
)
from routerinterp.representations.ipr03_r4.benchmark import (
    CPU_HOURLY_USD,
    GPU_HOURLY_USD,
)
from routerinterp.representations.ipr03_r4.spec import (
    CPU_TIMEOUT_SECONDS,
    GPU_TIMEOUT_SECONDS,
    MIN_CONDITION_FORWARDS,
    MIN_ENGINEERING_PACKS,
)
from routerinterp.representations.ipr03_r5.routing import NATURAL_CATEGORIES

CPU_BENCHMARK_COMPLETE_UNIT_SECONDS = 529.816062352
CPU_BENCHMARK_INPUT_LOAD_SECONDS = 2.667850319
CPU_BENCHMARK_BOOTSTRAP = 32
CPU_BENCHMARK_PERMUTATIONS = 2
CPU_PROCESS_SPEEDUP_4_WORKERS = 2.312078539
GPU_MODEL_LOAD_SECONDS = 44.428648441
GPU_SECONDS_PER_FORWARD = {
    127: 0.6431364451250001,
    173: 0.7163550572500004,
    202: 0.7621863453750004,
}
T012_EXTRACTION_RECORDS = 120
T012_EXTRACTION_USD = 0.138474
PRODUCTION_UNITS = 15 * 7
CHECKPOINT_OVERHEAD_FRACTION = 0.10


def gpu_engineering_envelope() -> dict[str, Any]:
    rate = max(GPU_SECONDS_PER_FORWARD.values())
    forward_seconds = MIN_CONDITION_FORWARDS * rate
    # Chunks are separate invocations when projection exceeds half the timeout.
    chunk_limit = GPU_TIMEOUT_SECONDS * 0.5
    n_chunks = max(
        1, math.ceil((forward_seconds + GPU_MODEL_LOAD_SECONDS) / chunk_limit)
    )
    load_seconds = GPU_MODEL_LOAD_SECONDS * n_chunks
    checkpoint_seconds = CHECKPOINT_OVERHEAD_FRACTION * (forward_seconds + load_seconds)
    total_seconds = forward_seconds + load_seconds + checkpoint_seconds
    projected_usd = total_seconds / 3600.0 * GPU_HOURLY_USD
    return {
        "stage": "gpu_engineering_validation",
        "gpu": "L40S",
        "cpu_cores": 4,
        "memory_gib": 48,
        "timeout_seconds_per_invocation": GPU_TIMEOUT_SECONDS,
        "n_engineering_packs": MIN_ENGINEERING_PACKS,
        "n_condition_forwards": MIN_CONDITION_FORWARDS,
        "measured_seconds_per_forward_by_sequence_length": GPU_SECONDS_PER_FORWARD,
        "planning_seconds_per_forward": rate,
        "planning_rate_basis": "slowest measured sequence length, 202 tokens",
        "forward_seconds": forward_seconds,
        "model_load_seconds_per_invocation": GPU_MODEL_LOAD_SECONDS,
        "projected_invocations": n_chunks,
        "model_load_seconds_total": load_seconds,
        "checkpoint_overhead_fraction": CHECKPOINT_OVERHEAD_FRACTION,
        "checkpoint_overhead_seconds": checkpoint_seconds,
        "projected_seconds": total_seconds,
        "hourly_usd": GPU_HOURLY_USD,
        "projected_usd": projected_usd,
        "proposed_ceiling_usd": min(
            float(ENVELOPE_GPU_ENGINEERING_USD),
            math.ceil(projected_usd * 1.5 * 100) / 100,
        ),
        "historical_envelope_usd": ENVELOPE_GPU_ENGINEERING_USD,
        "benchmark_source": "execution_records/ipr_03_r4_2_d/gpu_verification.json",
        "limitation": (
            "Checkpoint overhead was not separately timed by the GPU benchmark; "
            "a 10% allowance is included."
        ),
    }


def cpu_analysis_envelope() -> dict[str, Any]:
    serial_seconds = (
        PRODUCTION_UNITS * CPU_BENCHMARK_COMPLETE_UNIT_SECONDS
        + CPU_BENCHMARK_INPUT_LOAD_SECONDS
    )
    return {
        "stage": "cpu_statistical_analysis",
        "cpu_cores": 8,
        "memory_gib": 32,
        "timeout_seconds_per_invocation": CPU_TIMEOUT_SECONDS,
        "n_units": PRODUCTION_UNITS,
        "n_bootstrap": 2000,
        "n_permutations": 200,
        "benchmark_unit_seconds": CPU_BENCHMARK_COMPLETE_UNIT_SECONDS,
        "benchmark_unit_bootstrap": CPU_BENCHMARK_BOOTSTRAP,
        "benchmark_unit_permutations": CPU_BENCHMARK_PERMUTATIONS,
        "reduced_setting_serial_seconds_for_105_units": serial_seconds,
        "reduced_setting_interpretation": (
            "duration of complete units at the benchmark's reduced bootstrap and "
            "permutation counts; it is not a permutation-specific runtime"
        ),
        "component_estimate": __import__(
            "routerinterp.representations.ipr03_r5.costs",
            fromlist=["cpu_component_estimate"],
        ).cpu_component_estimate(),
        "calibration": __import__(
            "routerinterp.representations.ipr03_r5.costs",
            fromlist=["calibration_plan"],
        ).calibration_plan(),
        "measured_process_speedup_4_workers": CPU_PROCESS_SPEEDUP_4_WORKERS,
        "hourly_usd": CPU_HOURLY_USD,
        "proposed_ceiling_usd": ENVELOPE_CPU_ANALYSIS_USD,
        "historical_envelope_usd": ENVELOPE_CPU_ANALYSIS_USD,
        "benchmark_source": (
            "execution_records/ipr_03_r4_2/lifecycle/cpu/"
            "IPR-03-R4.2-cpu-benchmark/retrieved/"
            "IPR-03-R4_2-cpu-benchmark-80b31767ed7a/benchmark.json"
        ),
        "limitation": (
            "The accepted CPU benchmark measured a complete unit at 32 bootstrap "
            "replicates and 2 permutations. It did not separate bootstrap and "
            "permutation cost, so production duration at 2,000 bootstrap replicates "
            "and 200 permutations remains unmeasured. The historical $25 envelope "
            "is retained as the proposed ceiling, and bounded chunks are required."
        ),
        "parallel_backend": "ProcessPoolExecutor",
    }


def routing_stage_envelope(
    *,
    n_records_requiring_reextraction: int,
) -> dict[str, Any]:
    per_record = T012_EXTRACTION_USD / T012_EXTRACTION_RECORDS
    reextraction = per_record * int(n_records_requiring_reextraction)
    audit_seconds = 1800.0
    audit_usd = audit_seconds / 3600.0 * CPU_HOURLY_USD
    return {
        "stage": "routing_trace_audit_and_reextraction",
        "audit": {
            "resource": "CPU",
            "cpu_cores": 8,
            "memory_gib": 32,
            "maximum_runtime_seconds": audit_seconds,
            "hourly_usd": CPU_HOURLY_USD,
            "proposed_ceiling_usd": 0.63,
            "timeout_cost_usd": audit_usd,
            "worker_limit_seconds": audit_seconds,
            "volume_directory": "t012/T012-B-routing-extraction-pilot",
        },
        "reextraction": {
            "required": n_records_requiring_reextraction > 0,
            "n_records": int(n_records_requiring_reextraction),
            "natural_contrast_categories": list(NATURAL_CATEGORIES),
            "reference_cost_usd": T012_EXTRACTION_USD,
            "reference_records": T012_EXTRACTION_RECORDS,
            "proportional_usd": reextraction,
            "proposed_ceiling_usd": round(math.ceil(reextraction * 2 * 100) / 100, 2),
            "justification": (
                "The committed T012 routing manifest contains 120 records from "
                "calmness, desperation, frustration and relaxation. Natural "
                "contrasts also require anxiety and fear, and each natural-contrast "
                "category has 120 discovery records. Records without routing traces "
                "cannot contribute matched-pair routing differences."
            ),
            "authorization": "separate authorization required; not launched",
        },
    }


def stage_plan(n_records_requiring_reextraction: int) -> dict[str, Any]:
    return {
        "task": "IPR-03-R5.1",
        "paid_execution_authorized": False,
        "stages": {
            "cpu_statistical_analysis": {
                **cpu_analysis_envelope(),
                "entrypoint": "modal_jobs/ipr03_r5_stages.py",
                "command": (
                    ".venv/bin/python modal_jobs/ipr03_r5_stages.py "
                    "--stage cpu_statistical_analysis"
                ),
            },
            "gpu_engineering_validation": {
                **gpu_engineering_envelope(),
                "entrypoint": "modal_jobs/ipr03_r5_stages.py",
                "command": (
                    ".venv/bin/python modal_jobs/ipr03_r5_stages.py "
                    "--stage gpu_engineering_validation"
                ),
            },
            "routing_trace_audit_and_reextraction": {
                **routing_stage_envelope(
                    n_records_requiring_reextraction=n_records_requiring_reextraction
                ),
                "entrypoint": "modal_jobs/ipr03_r5_stages.py",
                "command": (
                    ".venv/bin/python modal_jobs/ipr03_r5_stages.py "
                    "--stage routing_trace_audit"
                ),
            },
        },
    }
