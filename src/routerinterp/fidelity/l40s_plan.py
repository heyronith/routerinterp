"""L40S fidelity plans with corrected cost estimates (T005-S2-B).

Removes unsupported per-sequence timing caps. Uses actual answer-choice counts,
CPU/memory/startup/storage, and explicit timing assumptions. Default paid work
is deferred: only a separately authorized ≤$2 calibration-only run is prepared.
Larger benchmark sweeps wait for measured throughput.
"""

from __future__ import annotations

from typing import Any

from routerinterp.fidelity.hellaswag import HELLASWAG_N_CHOICES, HELLASWAG_N_FULL
from routerinterp.fidelity.throughput import (
    SEQUENCE_LENGTHS,
    conservative_sec_per_full_forward,
    smoke_linear_sec_per_full_forward,
)
from routerinterp.models.compute_cost import (
    ContinuationKind,
    CostInputs,
    estimate_package_cost,
    load_pricing,
)

STARTUP_SECONDS = 180.0
DEBUG_MULTIPLIER = 1.35
# Scenario defaults until calibration measures H1/H2 factors separately.
H1_CONTINUATION_FACTOR = 0.12
H2_CONTINUATION_FACTOR = 0.55
# CPU/memory planning for L40S container (explicit assumptions).
CPU_CORES = 4.0
MEMORY_GIB = 32.0
STORAGE_GIB_MONTHS = 0.0  # volume already provisioned; no new storage this stage
PHASE2_CEILING_USD = 15.0
CALIBRATION_CEILING_USD = 2.0
# ARC-Easy typical test cardinality (lock exact N at execution from JSONL).
ARC_EASY_N_FULL_ASSUMED = 2376


def _package(
    *,
    n_full: float,
    n_cont: float,
    cont_kind: ContinuationKind,
    cont_factor: float | None,
    seq_len: int,
    label: str,
    startup_seconds: float = STARTUP_SECONDS,
    include_cpu_memory: bool = True,
) -> dict[str, Any]:
    sec = conservative_sec_per_full_forward(seq_len)
    smoke = smoke_linear_sec_per_full_forward(seq_len)
    # GPU seconds ≈ full + cont + startup; mirror CPU/memory wall for the same
    # container lifetime (explicit assumption: CPU/memory billed while GPU runs).
    pricing = load_pricing()
    full_calls = n_full  # B=1
    cont_calls = n_cont
    factor = cont_factor if cont_factor is not None else 0.0
    gpu_active = full_calls * sec + cont_calls * sec * factor + startup_seconds
    cpu_core_seconds = CPU_CORES * gpu_active if include_cpu_memory else 0.0
    memory_gib_seconds = MEMORY_GIB * gpu_active if include_cpu_memory else 0.0
    inputs = CostInputs(
        n_full_forwards=n_full,
        n_cached_continuations=n_cont,
        continuation_kind=cont_kind,
        tokens_per_sequence=float(seq_len),
        continuation_cost_factor=cont_factor,
        sec_per_full_forward_b1=sec,
        gpu="L40S",
        startup_seconds=startup_seconds,
        debug_multiplier=DEBUG_MULTIPLIER,
        storage_gib_months=STORAGE_GIB_MONTHS,
        cpu_core_seconds=cpu_core_seconds,
        memory_gib_seconds=memory_gib_seconds,
    )
    breakdown = estimate_package_cost(inputs, pricing=pricing)
    return {
        "label": label,
        "inputs": {
            "n_full_forwards": n_full,
            "n_cached_continuations": n_cont,
            "continuation_kind": cont_kind.value,
            "seq_len": seq_len,
            "sec_per_full_forward_b1_smoke_linear": smoke,
            "sec_per_full_forward_b1_conservative": sec,
            "continuation_cost_factor": cont_factor,
            "startup_seconds": startup_seconds,
            "debug_multiplier": DEBUG_MULTIPLIER,
            "cpu_cores": CPU_CORES if include_cpu_memory else 0.0,
            "memory_gib": MEMORY_GIB if include_cpu_memory else 0.0,
            "cpu_core_seconds": cpu_core_seconds,
            "memory_gib_seconds": memory_gib_seconds,
            "storage_gib_months": STORAGE_GIB_MONTHS,
            "timing_assumptions": [
                "smoke_linear_from_s1_8tok_forward",
                "conservative_factor_1.25",
                "no_per_sequence_timing_caps",
                "cpu_memory_billed_for_gpu_active_wall",
            ],
        },
        "estimate_usd_with_debug": breakdown.with_debug_usd,
        "estimate_usd_subtotal": breakdown.subtotal_usd,
        "gpu_usd": breakdown.gpu_usd,
        "cpu_usd": breakdown.cpu_usd,
        "memory_usd": breakdown.memory_usd,
        "storage_usd": breakdown.storage_usd,
        "startup_usd": breakdown.startup_usd,
        "gpu_seconds": breakdown.gpu_seconds,
    }


def hellaswag_forward_count(n_examples: int) -> int:
    """Each example scores ``HELLASWAG_N_CHOICES`` independent full forwards."""
    if n_examples < 0:
        raise ValueError("n_examples must be non-negative")
    return int(n_examples) * HELLASWAG_N_CHOICES


def arc_easy_pair_forward_count(
    n_examples: int,
    *,
    mean_choices: float = 4.0,
) -> float:
    """Baseline + frozen each score ``mean_choices`` forwards per example."""
    if n_examples < 0:
        raise ValueError("n_examples must be non-negative")
    if mean_choices < 1:
        raise ValueError("mean_choices must be >= 1")
    return float(n_examples) * float(mean_choices) * 2.0


def calibration_only_l40s_plan() -> dict[str, Any]:
    """Separately authorized ≤$2 L40S calibration-only run (no benchmark sweeps)."""
    pricing = load_pricing()
    l40s = float(pricing["gpu_usd_per_sec"]["L40S"])
    # Per cell: 1 warmup + 3 timed. Modes: full, H1, H2. Seq: 32/128/256.
    # Cost model: count warmups+timed as full-equivalent for full mode; H1/H2
    # use kind-specific factors. Use seq=256 conservative seconds as upper bound
    # for all cells (overestimate; safe for ceiling check).
    repeats = 3
    warmup = 1
    n_cells = len(SEQUENCE_LENGTHS) * 3  # modes
    runs_per_cell = warmup + repeats
    # Attribute runs: 1/3 full, 1/3 H1, 1/3 H2 across sequence lengths.
    n_full = float(len(SEQUENCE_LENGTHS) * runs_per_cell)
    n_h1 = float(len(SEQUENCE_LENGTHS) * runs_per_cell)
    n_h2 = float(len(SEQUENCE_LENGTHS) * runs_per_cell)

    full_cost = _package(
        n_full=n_full,
        n_cont=0.0,
        cont_kind=ContinuationKind.NONE,
        cont_factor=None,
        seq_len=256,
        label="calib_full_forwards",
        startup_seconds=STARTUP_SECONDS / 3.0,
    )
    h1_cost = _package(
        n_full=0.0,
        n_cont=n_h1,
        cont_kind=ContinuationKind.H1_THREE_LAYER,
        cont_factor=H1_CONTINUATION_FACTOR,
        seq_len=256,
        label="calib_h1_continuations",
        startup_seconds=STARTUP_SECONDS / 3.0,
    )
    h2_cost = _package(
        n_full=0.0,
        n_cont=n_h2,
        cont_kind=ContinuationKind.H2_FULL_TAIL,
        cont_factor=H2_CONTINUATION_FACTOR,
        seq_len=256,
        label="calib_h2_continuations",
        startup_seconds=STARTUP_SECONDS / 3.0,
    )
    total = (
        float(full_cost["estimate_usd_with_debug"])
        + float(h1_cost["estimate_usd_with_debug"])
        + float(h2_cost["estimate_usd_with_debug"])
    )
    return {
        "task_id": "T005-S2-B-CALIB",
        "gpu": "L40S",
        "l40s_usd_per_sec": l40s,
        "authorized": False,
        "executed": False,
        "ceiling_usd": CALIBRATION_CEILING_USD,
        "within_ceiling": total <= CALIBRATION_CEILING_USD,
        "conservative_total_usd_with_debug": total,
        "n_cells": n_cells,
        "repeats_per_cell": repeats,
        "warmup_runs": warmup,
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "modes": ["full_forward", "h1_continuation", "h2_continuation"],
        "components": {
            "full_forward": full_cost,
            "h1_continuation": h1_cost,
            "h2_continuation": h2_cost,
        },
        "deferred": [
            "hellaswag_n100",
            "hellaswag_n1000",
            "hellaswag_full",
            "arc_easy_frozen_expert_subset",
            "arc_easy_frozen_expert_full",
        ],
        "abort_rule": (
            f"Do not exceed ${CALIBRATION_CEILING_USD}; stop on failure; "
            "do not open benchmark sweeps until measured throughput is recorded"
        ),
        "notes": [
            "Calibration only — no HellaSwag / ARC-Easy paid execution",
            "Uses uncapped smoke-linear×1.25 timing (no unsupported caps)",
            "Requires separate explicit user authorization before launch",
        ],
    }


def staged_l40s_fidelity_plan() -> dict[str, Any]:
    """Full staged plan with corrected choice counts; sweeps deferred by default."""
    pricing = load_pricing()
    l40s = float(pricing["gpu_usd_per_sec"]["L40S"])
    calib = calibration_only_l40s_plan()

    deferred_stages: list[dict[str, Any]] = [
        {
            "order": 2,
            "name": "hellaswag_n100",
            "in_default_envelope": False,
            "deferred_until_measured_throughput": True,
            "requires_prior_success": ["throughput_calibration"],
            "stop_on_failure": True,
            "cost": _package(
                n_full=float(hellaswag_forward_count(100)),
                n_cont=0.0,
                cont_kind=ContinuationKind.NONE,
                cont_factor=None,
                seq_len=256,
                label="hellaswag_100",
            ),
            "choice_accounting": {
                "n_examples": 100,
                "n_choices": HELLASWAG_N_CHOICES,
                "n_full_forwards": hellaswag_forward_count(100),
            },
        },
        {
            "order": 3,
            "name": "hellaswag_n1000",
            "in_default_envelope": False,
            "deferred_until_measured_throughput": True,
            "requires_prior_success": ["hellaswag_n100"],
            "stop_on_failure": True,
            "cost": _package(
                n_full=float(hellaswag_forward_count(1000)),
                n_cont=0.0,
                cont_kind=ContinuationKind.NONE,
                cont_factor=None,
                seq_len=256,
                label="hellaswag_1000",
            ),
            "choice_accounting": {
                "n_examples": 1000,
                "n_choices": HELLASWAG_N_CHOICES,
                "n_full_forwards": hellaswag_forward_count(1000),
            },
        },
        {
            "order": 4,
            "name": "arc_easy_frozen_expert_subset",
            "in_default_envelope": False,
            "deferred_until_measured_throughput": True,
            "requires_prior_success": ["hellaswag_n1000"],
            "stop_on_failure": True,
            "cost": _package(
                n_full=arc_easy_pair_forward_count(250, mean_choices=4.0),
                n_cont=0.0,
                cont_kind=ContinuationKind.NONE,
                cont_factor=None,
                seq_len=256,
                label="arc_easy_subset",
            ),
            "choice_accounting": {
                "n_examples": 250,
                "mean_choices": 4.0,
                "baseline_plus_frozen": True,
                "n_full_forwards": arc_easy_pair_forward_count(250),
            },
        },
        {
            "order": 5,
            "name": f"hellaswag_n{HELLASWAG_N_FULL}",
            "in_default_envelope": False,
            "requires_explicit_authorization": True,
            "deferred_until_measured_throughput": True,
            "requires_prior_success": ["hellaswag_n1000"],
            "stop_on_failure": True,
            "cost": _package(
                n_full=float(hellaswag_forward_count(HELLASWAG_N_FULL)),
                n_cont=0.0,
                cont_kind=ContinuationKind.NONE,
                cont_factor=None,
                seq_len=256,
                label="hellaswag_full",
            ),
            "choice_accounting": {
                "n_examples": HELLASWAG_N_FULL,
                "n_choices": HELLASWAG_N_CHOICES,
                "n_full_forwards": hellaswag_forward_count(HELLASWAG_N_FULL),
            },
        },
        {
            "order": 6,
            "name": "arc_easy_frozen_expert_full",
            "in_default_envelope": False,
            "requires_explicit_authorization": True,
            "deferred_until_measured_throughput": True,
            "requires_prior_success": ["arc_easy_frozen_expert_subset"],
            "stop_on_failure": True,
            "cost": _package(
                n_full=arc_easy_pair_forward_count(
                    ARC_EASY_N_FULL_ASSUMED, mean_choices=4.0
                ),
                n_cont=0.0,
                cont_kind=ContinuationKind.NONE,
                cont_factor=None,
                seq_len=256,
                label="arc_easy_full",
            ),
            "choice_accounting": {
                "n_examples_assumed": ARC_EASY_N_FULL_ASSUMED,
                "mean_choices": 4.0,
                "baseline_plus_frozen": True,
                "n_full_forwards": arc_easy_pair_forward_count(ARC_EASY_N_FULL_ASSUMED),
                "note": "Lock exact N from ARC-Easy JSONL at execution",
            },
        },
    ]

    default_stages: list[dict[str, Any]] = [
        {
            "order": 1,
            "name": "throughput_calibration",
            "in_default_envelope": True,
            "requires_prior_success": [],
            "stop_on_failure": True,
            "calibration_only": True,
            "cost_ceiling_usd": CALIBRATION_CEILING_USD,
            "plan": calib,
            "cost": {
                "label": "throughput_32_128_256_full_h1_h2",
                "estimate_usd_with_debug": calib["conservative_total_usd_with_debug"],
                "estimate_usd_subtotal": calib["conservative_total_usd_with_debug"]
                / DEBUG_MULTIPLIER,
            },
        },
        {
            "order": 1.5,
            "name": "independent_numerical_reference",
            "in_default_envelope": True,
            "requires_prior_success": [],
            "stop_on_failure": True,
            "gpu_usd": 0.0,
            "note": "CPU formula / fixture site capture; no GPU",
        },
    ]

    default_total = float(calib["conservative_total_usd_with_debug"])
    deferred_total = sum(
        float(s["cost"]["estimate_usd_with_debug"]) for s in deferred_stages
    )
    return {
        "task_id": "T005-S2-B-PLAN",
        "gpu": "L40S",
        "l40s_usd_per_sec": l40s,
        "authorized": False,
        "executed": False,
        "no_retries": True,
        "no_gpu_substitution": True,
        "no_custom_cuda": True,
        "default_stages": default_stages,
        "deferred_stages": deferred_stages,
        "optional_stages": deferred_stages,
        "stages": default_stages,
        "conservative_default_envelope_usd": default_total,
        "conservative_total_usd_with_debug": default_total,
        "deferred_additional_usd": deferred_total,
        "optional_additional_usd": deferred_total,
        "phase2_instrumentation_ceiling_usd": PHASE2_CEILING_USD,
        "calibration_ceiling_usd": CALIBRATION_CEILING_USD,
        "within_phase2_ceiling": default_total <= PHASE2_CEILING_USD,
        "within_calibration_ceiling": default_total <= CALIBRATION_CEILING_USD,
        "timing_caps_removed": True,
        "abort_rule": (
            "Authorize calibration only (≤$2). Stop on failure. Do not open "
            "deferred HellaSwag/ARC stages until measured throughput recalibrates "
            f"costs within an explicitly authorized envelope (phase-2 ceiling "
            f"${PHASE2_CEILING_USD})"
        ),
        "notes": [
            "Default envelope: ≤$2 calibration-only (full/H1/H2 @ 32/128/256)",
            "HellaSwag costs use 4 forwards per example (choice count)",
            "ARC-Easy costs use mean_choices×2 (baseline+frozen)",
            "Unsupported per-seq timing caps removed; smoke-linear×1.25 explicit",
            "CPU/memory/startup/storage included in package estimates",
        ],
    }
