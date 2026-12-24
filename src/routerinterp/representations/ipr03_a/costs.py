"""Forward-count and USD estimate for the IPR-03-A exploratory campaign."""

from __future__ import annotations

import math
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.spec import (
    CHECKPOINT_OVERHEAD_FRACTION,
    DISCRIMINANT_DIRECTIONS,
    ENSEMBLE_FAMILIES,
    EXPLORATORY_ENSEMBLE_SIZE,
    GPU_MODEL_LOAD_SECONDS,
    GPU_SCALEDOWN_WINDOW_SECONDS,
    GPU_SECONDS_PER_FORWARD,
    GPU_STARTUP_OVERHEAD_SECONDS,
    GPU_TIMEOUT_SECONDS,
    GPU_USD_PER_SECOND,
    N_DOSES,
    N_PROMPTS,
    N_PROMPTS_PER_INVOCATION,
    PLANNING_CEILING_USD,
    PROPOSED_FUNCTION_TIMEOUT_SECONDS,
    TIMEOUT_MULTIPLIER,
)
from routerinterp.representations.ipr03_r1.spec import RUNTIME_TIMEOUT_FRACTION_MAX


def n_directions(ensemble_size: int = EXPLORATORY_ENSEMBLE_SIZE) -> int:
    return (
        1 + len(ENSEMBLE_FAMILIES) * int(ensemble_size) + len(DISCRIMINANT_DIRECTIONS)
    )


def n_treatment_forwards(
    *,
    n_prompts: int = N_PROMPTS,
    ensemble_size: int = EXPLORATORY_ENSEMBLE_SIZE,
    n_doses: int = N_DOSES,
) -> int:
    return int(n_prompts) * n_directions(ensemble_size) * 2 * int(n_doses)


def _usd(seconds: float) -> float:
    return float(seconds * GPU_USD_PER_SECOND)


def _invocation(n_forwards: int, *, timeout_seconds: float) -> dict[str, Any]:
    compute = float(n_forwards) * GPU_SECONDS_PER_FORWARD
    wall = (compute + GPU_MODEL_LOAD_SECONDS) * (1.0 + CHECKPOINT_OVERHEAD_FRACTION)
    timeout_wall = wall * TIMEOUT_MULTIPLIER
    return {
        "n_forward_equivalents": int(n_forwards),
        "projected_wall_seconds": wall,
        "projected_usd": _usd(wall),
        "timeout_reservation_usd": _usd(timeout_wall),
        "timeout_fraction_of_historical_3600s": wall / float(GPU_TIMEOUT_SECONDS),
        "within_50_percent_historical_timeout": bool(
            wall <= float(GPU_TIMEOUT_SECONDS) * float(RUNTIME_TIMEOUT_FRACTION_MAX)
        ),
        "proposed_function_timeout_seconds": float(timeout_seconds),
        "within_50_percent_proposed_timeout": bool(
            wall <= float(timeout_seconds) * float(RUNTIME_TIMEOUT_FRACTION_MAX)
        ),
    }


def exploratory_cost_estimate(
    *,
    ensemble_size: int = EXPLORATORY_ENSEMBLE_SIZE,
    include_t015: bool = True,
    include_t016: bool = True,
) -> dict[str, Any]:
    n_b = n_treatment_forwards(ensemble_size=ensemble_size)
    n_preflight = 16
    n_t013_14 = N_PROMPTS + n_b
    n_t015 = n_b if include_t015 else 0
    n_t016 = n_b if include_t016 else 0
    timeout_seconds = float(PROPOSED_FUNCTION_TIMEOUT_SECONDS)
    preflight = _invocation(n_preflight, timeout_seconds=timeout_seconds)
    n_eval = int(math.ceil(N_PROMPTS / N_PROMPTS_PER_INVOCATION))
    per_prompt = 1 + (n_directions(ensemble_size) * 2 * N_DOSES)
    if include_t015:
        per_prompt += n_directions(ensemble_size) * 2 * N_DOSES
    if include_t016:
        per_prompt += n_directions(ensemble_size) * 2 * N_DOSES
    invocations = []
    remaining = N_PROMPTS
    for index in range(n_eval):
        n_prompts = min(N_PROMPTS_PER_INVOCATION, remaining)
        remaining -= n_prompts
        invocations.append(
            {
                "invocation_index": index,
                "n_prompts": n_prompts,
                **_invocation(n_prompts * per_prompt, timeout_seconds=timeout_seconds),
            }
        )
    projected = float(preflight["projected_usd"]) + sum(
        float(item["projected_usd"]) for item in invocations
    )
    per_invocation_reservation = _usd(
        timeout_seconds
        + float(GPU_STARTUP_OVERHEAD_SECONDS)
        + float(GPU_SCALEDOWN_WINDOW_SECONDS)
    )
    sequential_peak = (
        projected - float(invocations[-1]["projected_usd"]) + per_invocation_reservation
    )
    historical_reservation = _usd(
        float(GPU_TIMEOUT_SECONDS)
        + float(GPU_STARTUP_OVERHEAD_SECONDS)
        + float(GPU_SCALEDOWN_WINDOW_SECONDS)
    )
    historical_sequential_peak = (
        projected - float(invocations[-1]["projected_usd"]) + historical_reservation
    )
    if not preflight["within_50_percent_historical_timeout"] or not all(
        item["within_50_percent_historical_timeout"] for item in invocations
    ):
        raise PreflightError(
            "exploratory invocation exceeds 50% of the historical GPU timeout"
        )
    if not all(item["within_50_percent_proposed_timeout"] for item in invocations):
        raise PreflightError(
            "exploratory invocation exceeds 50% of the proposed GPU timeout"
        )
    if projected > PLANNING_CEILING_USD:
        raise PreflightError(
            "projected exploratory cost exceeds the $4 planning ceiling"
        )
    if sequential_peak > PLANNING_CEILING_USD:
        raise PreflightError(
            "sequential peak under the proposed timeout exceeds the $4 planning ceiling"
        )
    return {
        "ok": True,
        "scope": "ipr03_a_exploratory_planning_only",
        "paid_execution_authorized": False,
        "seconds_per_forward": GPU_SECONDS_PER_FORWARD,
        "usd_per_second": GPU_USD_PER_SECOND,
        "n_prompts": N_PROMPTS,
        "n_topics": 12,
        "ensemble_size_per_family": ensemble_size,
        "n_ensemble_families": len(ENSEMBLE_FAMILIES),
        "n_discriminant_directions": len(DISCRIMINANT_DIRECTIONS),
        "n_directions": n_directions(ensemble_size),
        "n_doses": N_DOSES,
        "n_signs": 2,
        "include_t015": include_t015,
        "include_t016": include_t016,
        "n_preflight_forwards": n_preflight,
        "n_t013_t014_forwards": n_t013_14,
        "n_t015_forwards": n_t015,
        "n_t016_forwards": n_t016,
        "n_forward_equivalents": n_preflight + n_t013_14 + n_t015 + n_t016,
        "n_evaluation_invocations": n_eval,
        "n_prompts_per_invocation": N_PROMPTS_PER_INVOCATION,
        "preflight": preflight,
        "invocations": invocations,
        "projected_usd_total": projected,
        "planning_ceiling_usd": PLANNING_CEILING_USD,
        "proposed_function_timeout_seconds": timeout_seconds,
        "per_invocation_timeout_reservation_usd": per_invocation_reservation,
        "sequential_peak_usd": sequential_peak,
        "historical_3600s_timeout_reservation_usd": historical_reservation,
        "historical_3600s_sequential_peak_usd": historical_sequential_peak,
        "ceiling_covers_projected_total": True,
        "ceiling_covers_proposed_timeout_sequential_peak": True,
        "historical_3600s_sequential_peak_exceeds_ceiling": bool(
            historical_sequential_peak > PLANNING_CEILING_USD
        ),
        "confirmatory_32_draw_ensembles_not_claimed": True,
        "priority_if_runtime_exceeds_plan": "T013-T014",
        "itemization": (
            f"16 Path-C calibration condition-A preflight forwards, then "
            f"{N_PROMPTS} validation prompts with condition A plus "
            f"{n_directions(ensemble_size)} directions x 2 signs"
            + (" plus C and D" if include_t015 and include_t016 else "")
            + f", split across {n_eval} evaluation invocations of at most "
            f"{N_PROMPTS_PER_INVOCATION} prompts. Ensemble size {ensemble_size} "
            "keeps every required control family. Confirmatory 32-draw "
            "ensembles do not fit the $4 planning ceiling and are reserved "
            "for a later confirmatory lock."
        ),
    }


def ensemble_size_scan() -> dict[str, Any]:
    rows = []
    for size in (1, 2, 4, 8, 16, 32):
        n_b = n_treatment_forwards(ensemble_size=size)
        full_forwards = 16 + N_PROMPTS + 3 * n_b
        t013_forwards = 16 + N_PROMPTS + n_b
        rows.append(
            {
                "ensemble_size": size,
                "n_directions": n_directions(size),
                "full_campaign_forwards": full_forwards,
                "t013_t014_forwards": t013_forwards,
            }
        )
    return {
        "locked_ensemble_size": EXPLORATORY_ENSEMBLE_SIZE,
        "locked_because": (
            "Size 4 is the largest power-of-two subset of the frozen 32-draw "
            "ensembles for which the full T013-T016 campaign fits the $4 "
            "planning ceiling with sequential-peak headroom under the proposed "
            "1,200 s function timeout, without dropping any control family."
        ),
        "rows": rows,
    }
