"""Staged L40S fidelity execution plan with conservative cost estimates.

Preparation only — does not authorize or launch spend.

Default envelope covers throughput calibration + numerical gate + HellaSwag
100/1000 + ARC-Easy subset. Full HellaSwag / full ARC-Easy are optional stages
that require explicit authorization after measured throughput recalibration.
"""

from __future__ import annotations

from typing import Any

from routerinterp.fidelity.hellaswag import HELLASWAG_N_FULL
from routerinterp.fidelity.throughput import (
    S1_SMOKE_FORWARD_SECONDS,
    S1_SMOKE_TOKENS,
    SEQUENCE_LENGTHS,
)
from routerinterp.models.compute_cost import (
    ContinuationKind,
    CostInputs,
    estimate_package_cost,
    load_pricing,
)

STARTUP_SECONDS = 180.0
DEBUG_MULTIPLIER = 1.35
CONTINUATION_FACTOR = 0.55
# Docs/COMPUTE_FEASIBILITY.md: L40S B=1 ~200 tok planning band 0.3–1.0 s.
# Cap smoke-linear scaling so planning stays conservative but finite.
FEASIBILITY_SEC_AT_200 = 1.0
PHASE2_CEILING_USD = 15.0


def conservative_sec_per_full_forward(seq_len: int) -> float:
    """Conservative L40S full-forward seconds for planning.

    Take the max of (a) smoke-linear estimate and (b) feasibility-doc scale at
    200 tokens, then apply a 1.25× safety factor, capped per sequence length.
    """
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    smoke_linear = S1_SMOKE_FORWARD_SECONDS * (seq_len / float(S1_SMOKE_TOKENS))
    feas = FEASIBILITY_SEC_AT_200 * (seq_len / 200.0)
    # Prefer the *larger* of smoke-linear and feasibility so we do not under-plan,
    # but cap aggressively for long sequences until measured.
    raw = max(smoke_linear, feas) * 1.25
    caps = {32: 0.75, 128: 1.5, 256: 2.5}
    cap = caps.get(seq_len, 2.5 * (seq_len / 256.0))
    return float(min(raw, cap))


def _stage_cost(
    *,
    n_full: float,
    n_cont: float,
    seq_len: int,
    label: str,
) -> dict[str, Any]:
    sec = conservative_sec_per_full_forward(seq_len)
    inputs = CostInputs(
        n_full_forwards=n_full,
        n_cached_continuations=n_cont,
        continuation_kind=(
            ContinuationKind.H2_FULL_TAIL if n_cont else ContinuationKind.NONE
        ),
        tokens_per_sequence=float(seq_len),
        continuation_cost_factor=CONTINUATION_FACTOR if n_cont else None,
        sec_per_full_forward_b1=sec,
        gpu="L40S",
        startup_seconds=STARTUP_SECONDS,
        debug_multiplier=DEBUG_MULTIPLIER,
    )
    breakdown = estimate_package_cost(inputs)
    return {
        "label": label,
        "inputs": {
            "n_full_forwards": n_full,
            "n_cached_continuations": n_cont,
            "seq_len": seq_len,
            "sec_per_full_forward_b1_conservative": sec,
            "continuation_cost_factor": CONTINUATION_FACTOR if n_cont else None,
            "startup_seconds": STARTUP_SECONDS,
            "debug_multiplier": DEBUG_MULTIPLIER,
        },
        "estimate_usd_with_debug": breakdown.with_debug_usd,
        "estimate_usd_subtotal": breakdown.subtotal_usd,
        "gpu_seconds": breakdown.gpu_seconds,
    }


def staged_l40s_fidelity_plan() -> dict[str, Any]:
    """Build the staged L40S plan and conservative USD envelopes."""
    pricing = load_pricing()
    l40s = float(pricing["gpu_usd_per_sec"]["L40S"])

    default_stages: list[dict[str, Any]] = [
        {
            "order": 1,
            "name": "throughput_calibration",
            "in_default_envelope": True,
            "requires_prior_success": [],
            "stop_on_failure": True,
            "cost": _stage_cost(
                n_full=float(len(SEQUENCE_LENGTHS) * 3),
                n_cont=float(len(SEQUENCE_LENGTHS) * 3),
                seq_len=256,
                label="throughput_32_128_256",
            ),
        },
        {
            "order": 2,
            "name": "independent_numerical_reference",
            "in_default_envelope": True,
            "requires_prior_success": ["throughput_calibration"],
            "stop_on_failure": True,
            "gpu_usd": 0.0,
            "note": "CPU formula / optional xLLM differential; no GPU",
        },
        {
            "order": 3,
            "name": "hellaswag_n100",
            "in_default_envelope": True,
            "requires_prior_success": ["independent_numerical_reference"],
            "stop_on_failure": True,
            "cost": _stage_cost(
                n_full=100.0,
                n_cont=0.0,
                seq_len=256,
                label="hellaswag_100",
            ),
        },
        {
            "order": 4,
            "name": "hellaswag_n1000",
            "in_default_envelope": True,
            "requires_prior_success": ["hellaswag_n100"],
            "stop_on_failure": True,
            "cost": _stage_cost(
                n_full=1000.0,
                n_cont=0.0,
                seq_len=256,
                label="hellaswag_1000",
            ),
        },
        {
            "order": 5,
            "name": "arc_easy_frozen_expert_subset",
            "in_default_envelope": True,
            "requires_prior_success": ["hellaswag_n1000"],
            "stop_on_failure": True,
            "cost": _stage_cost(
                n_full=1000.0,  # baseline + treatment ≈ 500 each
                n_cont=0.0,
                seq_len=256,
                label="arc_easy_subset",
            ),
        },
    ]

    optional_stages: list[dict[str, Any]] = [
        {
            "order": 6,
            "name": f"hellaswag_n{HELLASWAG_N_FULL}",
            "in_default_envelope": False,
            "requires_explicit_authorization": True,
            "requires_prior_success": ["hellaswag_n1000"],
            "stop_on_failure": True,
            "cost": _stage_cost(
                n_full=float(HELLASWAG_N_FULL),
                n_cont=0.0,
                seq_len=256,
                label="hellaswag_full",
            ),
            "note": (
                "Optional full val; authorize only after throughput "
                "recalibration and n1000 gate"
            ),
        },
        {
            "order": 7,
            "name": "arc_easy_frozen_expert_full",
            "in_default_envelope": False,
            "requires_explicit_authorization": True,
            "requires_prior_success": ["arc_easy_frozen_expert_subset"],
            "stop_on_failure": True,
            "cost": _stage_cost(
                n_full=4752.0,  # ~2376 * 2 (baseline+treatment); lock N at exec
                n_cont=0.0,
                seq_len=256,
                label="arc_easy_full",
            ),
        },
    ]

    def _sum(stages: list[dict[str, Any]]) -> float:
        total = 0.0
        for stage in stages:
            if "cost" in stage:
                total += float(stage["cost"]["estimate_usd_with_debug"])
            else:
                total += float(stage.get("gpu_usd") or 0.0)
        return total

    default_total = _sum(default_stages)
    optional_total = _sum(optional_stages)
    return {
        "task_id": "T005-S2-A-PLAN",
        "gpu": "L40S",
        "l40s_usd_per_sec": l40s,
        "authorized": False,
        "executed": False,
        "no_retries": True,
        "no_gpu_substitution": True,
        "no_custom_cuda": True,
        "default_stages": default_stages,
        "optional_stages": optional_stages,
        # Back-compat alias used by tests/summary: default envelope stages.
        "stages": default_stages,
        "conservative_default_envelope_usd": default_total,
        "conservative_total_usd_with_debug": default_total,
        "optional_additional_usd": optional_total,
        "phase2_instrumentation_ceiling_usd": PHASE2_CEILING_USD,
        "within_phase2_ceiling": default_total <= PHASE2_CEILING_USD,
        "abort_rule": (
            "Stop immediately on any failed stage; do not open optional full "
            "stages unless measured throughput keeps the projected total "
            f"within the authorized envelope (phase-2 ceiling ${PHASE2_CEILING_USD})"
        ),
        "notes": [
            "Default envelope: throughput + CPU reference + HS 100/1000 + ARC-E subset",
            "Full HellaSwag / full ARC-Easy are optional and must be re-authorized",
            "Recalibrate sec_per_full_forward after throughput_calibration",
            "Published behavioral targets must be locked before paid eval",
        ],
    }
