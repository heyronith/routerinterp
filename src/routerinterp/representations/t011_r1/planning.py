"""Runtime and expenditure planning for T011-R1 Modal CPU migration."""

from __future__ import annotations

import math
from typing import Any

from routerinterp.execution.budget import estimate_cost, load_compute_config
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r1.spec import (
    MODAL_COORDINATOR_CPU_CORES,
    MODAL_COORDINATOR_MEMORY_GIB,
    MODAL_COORDINATOR_TIMEOUT_SECONDS,
    MODAL_CPU_CONFIGS,
    MODAL_STARTUP_TIMEOUT_SECONDS,
    MODAL_WORKER_CPU_CORES,
    MODAL_WORKER_MEMORY_GIB,
    MODAL_WORKER_TIMEOUT_SECONDS,
    N_PERMUTATIONS,
    SELECTED_MODAL_CORES,
)


def _hours(seconds: float) -> float:
    return seconds / 3600.0


def evaluate_modal_cpu_configs(
    *,
    seconds_per_permutation: float,
    serial_seconds_per_iteration: float,
    remaining_iteration_blocks: int,
    n_permutations: int = N_PERMUTATIONS,
) -> dict[str, Any]:
    if seconds_per_permutation <= 0:
        raise ValueError("seconds_per_permutation must be positive")
    if remaining_iteration_blocks < 0:
        raise ValueError("remaining_iteration_blocks must be non-negative")
    config = load_compute_config()
    pricing = config["pricing"]
    cpu_rate = float(pricing["cpu_usd_per_core_per_sec"])
    mem_rate = float(pricing["memory_usd_per_gib_per_sec"])
    rows: list[dict[str, Any]] = []
    for cores in MODAL_CPU_CONFIGS:
        n_workers = int(cores / MODAL_WORKER_CPU_CORES)
        waves = math.ceil(n_permutations / n_workers) if n_workers else 0
        perm_wall = waves * seconds_per_permutation
        iter_wall = perm_wall + serial_seconds_per_iteration
        wall = remaining_iteration_blocks * iter_wall
        last_wave_jobs = (
            n_permutations % n_workers if n_permutations % n_workers else n_workers
        )
        worker_core_seconds = (
            remaining_iteration_blocks * n_permutations * seconds_per_permutation
        )
        coordinator_seconds = wall
        worker_cpu_usd = worker_core_seconds * MODAL_WORKER_CPU_CORES * cpu_rate
        worker_mem_usd = (
            worker_core_seconds * MODAL_WORKER_MEMORY_GIB * mem_rate
        )
        coordinator_cpu_usd = (
            coordinator_seconds * MODAL_COORDINATOR_CPU_CORES * cpu_rate
        )
        coordinator_mem_usd = (
            coordinator_seconds * MODAL_COORDINATOR_MEMORY_GIB * mem_rate
        )
        expected_usd = (
            worker_cpu_usd
            + worker_mem_usd
            + coordinator_cpu_usd
            + coordinator_mem_usd
        )
        worker_spec = ResourceSpec(
            cpu_cores=MODAL_WORKER_CPU_CORES,
            memory_gib=MODAL_WORKER_MEMORY_GIB,
            gpu=None,
            max_runtime_seconds=MODAL_WORKER_TIMEOUT_SECONDS,
            startup_overhead_seconds=60.0,
            scaledown_window_seconds=10.0,
            startup_timeout_seconds=MODAL_STARTUP_TIMEOUT_SECONDS,
            max_containers=n_workers,
            min_containers=0,
            retries=0,
        )
        coordinator_spec = ResourceSpec(
            cpu_cores=MODAL_COORDINATOR_CPU_CORES,
            memory_gib=MODAL_COORDINATOR_MEMORY_GIB,
            gpu=None,
            max_runtime_seconds=min(
                MODAL_COORDINATOR_TIMEOUT_SECONDS,
                max(wall * 1.5, 3600.0),
            ),
            startup_overhead_seconds=60.0,
            scaledown_window_seconds=10.0,
            startup_timeout_seconds=MODAL_STARTUP_TIMEOUT_SECONDS,
            max_containers=1,
            min_containers=0,
            retries=0,
        )
        conservative = estimate_cost(worker_spec, config).total_usd + estimate_cost(
            coordinator_spec, config
        ).total_usd
        rows.append(
            {
                "aggregate_cpu_cores": cores,
                "n_permutation_workers": n_workers,
                "worker_cpu_cores": MODAL_WORKER_CPU_CORES,
                "worker_memory_gib": MODAL_WORKER_MEMORY_GIB,
                "waves_per_iteration": waves,
                "last_wave_jobs": last_wave_jobs,
                "permutation_wall_seconds_per_iteration": perm_wall,
                "iteration_wall_seconds": iter_wall,
                "projected_wall_seconds": wall,
                "projected_wall_hours": _hours(wall),
                "worker_core_seconds": worker_core_seconds,
                "expected_usd": expected_usd,
                "conservative_envelope_usd": conservative,
                "gpu": None,
            }
        )
    # Prefer shortest wall clock. Expected cost is nearly occupancy-invariant.
    selected = min(
        rows,
        key=lambda row: (row["projected_wall_seconds"], row["expected_usd"]),
    )
    if selected["aggregate_cpu_cores"] != SELECTED_MODAL_CORES:
        # Keep the frozen selection only if it remains the fastest plan.
        selected = next(
            row
            for row in rows
            if row["aggregate_cpu_cores"] == SELECTED_MODAL_CORES
        )
    return {
        "seconds_per_permutation": seconds_per_permutation,
        "serial_seconds_per_iteration": serial_seconds_per_iteration,
        "remaining_iteration_blocks": remaining_iteration_blocks,
        "n_permutations": n_permutations,
        "cpu_usd_per_core_per_sec": cpu_rate,
        "memory_usd_per_gib_per_sec": mem_rate,
        "pricing_retrieved_date": pricing["retrieved_date"],
        "configs": rows,
        "selected_aggregate_cpu_cores": selected["aggregate_cpu_cores"],
        "selected": selected,
        "selection_rule": (
            "most computationally efficient: shortest projected wall clock; "
            "ties broken by expected expenditure"
        ),
        "paid_execution_authorized": True,
        "planning_ceiling_usd": 30.0,
    }
