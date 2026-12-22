"""F8 runtime-bound assessment for remaining pre-T013 paid stages."""

from __future__ import annotations

import math
from typing import Any

from routerinterp.representations.ipr03_r4.benchmark import GPU_HOURLY_USD
from routerinterp.representations.ipr03_r4.chunking import build_chunk_plan
from routerinterp.representations.ipr03_r4.spec import GPU_TIMEOUT_SECONDS
from routerinterp.representations.ipr03_r5.campaign import REEXTRACTION_TIMEOUT_SECONDS
from routerinterp.representations.ipr03_r5.costs import measured_gpu_engineering_cost
from routerinterp.representations.ipr03_r5.planning import GPU_MODEL_LOAD_SECONDS

T012_EXTRACTION_RECORDS = 120
T012_EXTRACTION_MONITOR_SECONDS = 113.62507104873657
T012_SECONDS_PER_RECORD = T012_EXTRACTION_MONITOR_SECONDS / T012_EXTRACTION_RECORDS
REEXTRACTION_RECORDS = 600
PERSISTENCE_OVERHEAD_FRACTION = 0.10
CHECKPOINT_OVERHEAD_FRACTION = 0.10


def reextraction_runtime_bound() -> dict[str, Any]:
    forward = REEXTRACTION_RECORDS * T012_SECONDS_PER_RECORD
    load = GPU_MODEL_LOAD_SECONDS
    persistence = PERSISTENCE_OVERHEAD_FRACTION * (forward + load)
    checkpoint = CHECKPOINT_OVERHEAD_FRACTION * (forward + load)
    total = forward + load + persistence + checkpoint
    limit = REEXTRACTION_TIMEOUT_SECONDS * 0.5
    unit_ids = [f"record_{i:04d}" for i in range(REEXTRACTION_RECORDS)]
    # Per-record projection includes a share of load only for the unchunked total.
    # Chunk planning uses the measured per-record rate and adds load per invocation.
    per_record = (forward + persistence + checkpoint) / REEXTRACTION_RECORDS
    capacity = max(1, int((limit - load) // per_record))
    chunks = []
    for start in range(0, REEXTRACTION_RECORDS, capacity):
        ids = unit_ids[start : start + capacity]
        projected = load + per_record * len(ids)
        chunks.append(
            {
                "chunk_id": f"reextract_{len(chunks):04d}",
                "unit_ids": ids,
                "projected_seconds": projected,
            }
        )
    plan = build_chunk_plan(
        unit_ids=unit_ids,
        projected_seconds=sum(chunk["projected_seconds"] for chunk in chunks),
        timeout_seconds=REEXTRACTION_TIMEOUT_SECONDS,
        requested_plan=chunks,
    )
    projected_usd = (
        sum(chunk["projected_seconds"] for chunk in chunks) / 3600.0 * GPU_HOURLY_USD
    )
    return {
        "ok": all(chunk["projected_seconds"] <= limit for chunk in chunks),
        "benchmark_basis": (
            "T012-B routing extraction monitor elapsed time for 120 records, "
            "plus accepted GPU model-load measurement"
        ),
        "t012_monitor_seconds": T012_EXTRACTION_MONITOR_SECONDS,
        "seconds_per_record": T012_SECONDS_PER_RECORD,
        "n_records": REEXTRACTION_RECORDS,
        "model_load_seconds_per_invocation": load,
        "persistence_overhead_fraction": PERSISTENCE_OVERHEAD_FRACTION,
        "checkpoint_overhead_fraction": CHECKPOINT_OVERHEAD_FRACTION,
        "unchunked_projected_seconds": total,
        "timeout_seconds": REEXTRACTION_TIMEOUT_SECONDS,
        "half_timeout_seconds": limit,
        "chunk_plan": plan,
        "projected_usd": projected_usd,
        "outstanding_benchmark_required": False,
        "limitation": (
            "T012 monitor time is an extraction-rate proxy. Persistence was not "
            "separately timed; a 10% persistence allowance and a 10% checkpoint "
            "allowance are included, and invocations are chunked to the 50% gate."
        ),
    }


def gpu_engineering_runtime_bound() -> dict[str, Any]:
    cost = measured_gpu_engineering_cost()
    forwards = int(cost["gpu_forward_units"])
    rate = float(cost["seconds_per_forward"])
    unit_ids = [f"forward_{i:04d}" for i in range(forwards)]
    limit = GPU_TIMEOUT_SECONDS * 0.5
    per_forward = rate * (1.0 + CHECKPOINT_OVERHEAD_FRACTION)
    capacity = max(1, int((limit - GPU_MODEL_LOAD_SECONDS) // per_forward))
    chunks = []
    for start in range(0, forwards, capacity):
        ids = unit_ids[start : start + capacity]
        projected = GPU_MODEL_LOAD_SECONDS + per_forward * len(ids)
        chunks.append(
            {
                "chunk_id": f"gpu_{len(chunks):04d}",
                "unit_ids": ids,
                "projected_seconds": projected,
                "n_forwards": len(ids),
            }
        )
    plan = build_chunk_plan(
        unit_ids=unit_ids,
        projected_seconds=sum(chunk["projected_seconds"] for chunk in chunks),
        timeout_seconds=GPU_TIMEOUT_SECONDS,
        requested_plan=chunks,
    )
    projected_seconds = sum(chunk["projected_seconds"] for chunk in chunks)
    return {
        "ok": all(chunk["projected_seconds"] <= limit + 1e-9 for chunk in chunks),
        "benchmark_source": "execution_records/ipr_03_r4_2_d/gpu_verification.json",
        "seconds_per_forward": rate,
        "planning_rate": "slowest measured sequence length",
        "model_load_seconds_per_invocation": GPU_MODEL_LOAD_SECONDS,
        "checkpoint_overhead_fraction": CHECKPOINT_OVERHEAD_FRACTION,
        "n_condition_forwards": forwards,
        "timeout_seconds": GPU_TIMEOUT_SECONDS,
        "half_timeout_seconds": limit,
        "prior_cost_model_within_50pct_without_chunking": cost["within_50pct_timeout"],
        "chunk_plan": plan,
        "projected_seconds": projected_seconds,
        "projected_usd": projected_seconds / 3600.0 * GPU_HOURLY_USD,
        "outstanding_benchmark_required": False,
        "batch_size": 1,
        "batch_invariance_validated": False,
        "cost_model": "B=1 forwards",
        "limitation": (
            "The accepted GPU benchmark timed condition forwards and model load. "
            "Checkpoint and persistence overhead were not separately timed; a 10% "
            "allowance is included in each chunk projection."
        ),
    }


def runtime_assessment() -> dict[str, Any]:
    reextraction = reextraction_runtime_bound()
    gpu = gpu_engineering_runtime_bound()
    return {
        "ok": bool(reextraction["ok"] and gpu["ok"]),
        "f8_half_timeout_gate": True,
        "reextraction": reextraction,
        "gpu_engineering": gpu,
        "outstanding_benchmark_required": bool(
            reextraction["outstanding_benchmark_required"]
            or gpu["outstanding_benchmark_required"]
        ),
        "monitor_archives_function_timeout": True,
        "resampling": "topic_clustered_bootstrap_and_permutation",
    }


def proposed_ceiling(projected_usd: float) -> float:
    return math.ceil(float(projected_usd) * 1.5 * 100) / 100
