"""Forward-count and USD estimate for the IPR-03-A exploratory pilot."""

from __future__ import annotations

import math
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.spec import (
    BCD_FORWARDS_PER_SIGNED_DIRECTION,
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
    IDENTITY_FORWARDS_PER_PROMPT,
    N_PROMPTS,
    N_PROMPTS_PER_INVOCATION,
    N_SIGNED_PERTURBATIONS,
    PLANNING_CEILING_USD,
    PRODUCTION_LOOP_TIMES,
    PRODUCTION_RECURRENT_LAYERS,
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
    n_doses: int = 1,
) -> int:
    return int(n_prompts) * n_directions(ensemble_size) * 2 * int(n_doses)


def forwards_per_prompt(ensemble_size: int = EXPLORATORY_ENSEMBLE_SIZE) -> int:
    return (
        1
        + IDENTITY_FORWARDS_PER_PROMPT
        + n_directions(ensemble_size) * 2 * BCD_FORWARDS_PER_SIGNED_DIRECTION
    )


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
        "margin_under_50_percent_proposed_timeout_seconds": (
            float(timeout_seconds) * float(RUNTIME_TIMEOUT_FRACTION_MAX) - wall
        ),
    }


def exploratory_cost_estimate(
    *,
    ensemble_size: int = EXPLORATORY_ENSEMBLE_SIZE,
    include_t015: bool = True,
    include_t016: bool = True,
) -> dict[str, Any]:
    if not include_t015 or not include_t016:
        raise PreflightError(
            "the locked pilot costs C and D; partial campaigns are not the estimate"
        )
    timeout_seconds = float(PROPOSED_FUNCTION_TIMEOUT_SECONDS)
    per_prompt = forwards_per_prompt(ensemble_size)
    n_eval = int(math.ceil(N_PROMPTS / N_PROMPTS_PER_INVOCATION))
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
    projected = sum(float(item["projected_usd"]) for item in invocations)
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
    concurrent_reservation_usd = n_eval * per_invocation_reservation
    n_forwards = N_PROMPTS * per_prompt
    if not all(item["within_50_percent_historical_timeout"] for item in invocations):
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
        "scope": "ipr03_a_exploratory_pilot_implementation",
        "paid_execution_authorized": False,
        "seconds_per_forward": GPU_SECONDS_PER_FORWARD,
        "usd_per_second": GPU_USD_PER_SECOND,
        "n_prompts": N_PROMPTS,
        "n_topics": 12,
        "ensemble_size_per_family": ensemble_size,
        "n_ensemble_families": len(ENSEMBLE_FAMILIES),
        "n_discriminant_directions": len(DISCRIMINANT_DIRECTIONS),
        "n_directions": n_directions(ensemble_size),
        "n_doses": 1,
        "n_signs": 2,
        "n_signed_perturbation_checks_per_prompt": N_SIGNED_PERTURBATIONS,
        "signed_perturbation_checks_are_cpu_from_cached_A": True,
        "n_gpu_preflight_forwards": 0,
        "include_t015": True,
        "include_t016": True,
        "forwards_per_prompt": per_prompt,
        "n_condition_A_forwards": N_PROMPTS,
        "n_cached_A_equivalence_forwards": N_PROMPTS,
        "n_clamp_to_self_forwards": N_PROMPTS,
        "n_replay_to_self_forwards": N_PROMPTS,
        "n_bcd_forwards": N_PROMPTS * n_directions(ensemble_size) * 2 * 3,
        "n_forward_equivalents": n_forwards,
        "n_evaluation_invocations": n_eval,
        "n_prompts_per_invocation": N_PROMPTS_PER_INVOCATION,
        "invocations": invocations,
        "projected_usd_total": projected,
        "planning_ceiling_usd": PLANNING_CEILING_USD,
        "proposed_function_timeout_seconds": timeout_seconds,
        "per_invocation_timeout_reservation_usd": per_invocation_reservation,
        "sequential_peak_usd": sequential_peak,
        "historical_3600s_timeout_reservation_usd": historical_reservation,
        "historical_3600s_sequential_peak_usd": historical_sequential_peak,
        "concurrent_all_invocation_reservation_usd": concurrent_reservation_usd,
        "concurrent_reservations_exceed_ceiling": bool(
            concurrent_reservation_usd > PLANNING_CEILING_USD
        ),
        "sequential_execution_required": True,
        "runtime_assumptions": {
            "loop_times": PRODUCTION_LOOP_TIMES,
            "recurrent_core_layers": list(PRODUCTION_RECURRENT_LAYERS),
            "seconds_per_forward_source": (
                "Path-C calibration GPU_SECONDS_PER_FORWARD at locked "
                "recurrent depth 8"
            ),
            "checkpoint_overhead_fraction": CHECKPOINT_OVERHEAD_FRACTION,
            "model_load_seconds": GPU_MODEL_LOAD_SECONDS,
            "proposed_function_timeout_seconds": timeout_seconds,
            "forwards_per_prompt": per_prompt,
        },
        "ceiling_covers_projected_total": True,
        "ceiling_covers_proposed_timeout_sequential_peak": True,
        "ceiling_covers_historical_3600s_sequential_peak": bool(
            historical_sequential_peak <= PLANNING_CEILING_USD
        ),
        "historical_3600s_sequential_peak_exceeds_ceiling": bool(
            historical_sequential_peak > PLANNING_CEILING_USD
        ),
        "launch_must_use_proposed_timeout": True,
        "confirmatory_32_draw_ensembles_not_claimed": True,
        "itemization": (
            f"{N_PROMPTS} prompts × (1 condition A + 1 cached-A recapture + "
            "1 clamp-to-self + 1 replay-to-self + 25 directions × 2 signs × "
            f"B/C/D) = {n_forwards} forwards. The 50 signed perturbation checks "
            "run on CPU from each cached A state and add no GPU forwards. "
            f"Split across {n_eval} invocations of at most "
            f"{N_PROMPTS_PER_INVOCATION} prompts with a {timeout_seconds:.0f}s "
            "function timeout. $4 remains a planning ceiling, not authorized spend."
        ),
    }


def verify_actual_forward_counts(
    *,
    n_forwards: int,
    n_prompts: int,
    loop_times: int,
) -> dict[str, Any]:
    expected = int(n_prompts) * forwards_per_prompt()
    if int(n_forwards) != expected:
        raise PreflightError(
            f"actual forwards {n_forwards} differ from locked {expected}"
        )
    if int(loop_times) != PRODUCTION_LOOP_TIMES and int(n_prompts) == N_PROMPTS:
        raise PreflightError("production recurrent depth is not the locked 8")
    return {
        "ok": True,
        "n_forwards": int(n_forwards),
        "expected_forwards": expected,
        "n_prompts": int(n_prompts),
        "loop_times": int(loop_times),
        "forwards_per_prompt": forwards_per_prompt(),
    }


def verify_runtime_and_reservations() -> dict[str, Any]:
    cost = exploratory_cost_estimate()
    if cost["runtime_assumptions"]["loop_times"] != 8:
        raise PreflightError("cost model recurrent depth is not 8")
    if cost["forwards_per_prompt"] != 154:
        raise PreflightError("cost model forwards per prompt drifted from 154")
    if not all(
        item["within_50_percent_proposed_timeout"] for item in cost["invocations"]
    ):
        raise PreflightError("an invocation exceeds 50% of the 1800s timeout")
    if cost["sequential_peak_usd"] > PLANNING_CEILING_USD:
        raise PreflightError("sequential peak exceeds the $4 ceiling")
    if not cost["sequential_execution_required"]:
        raise PreflightError("campaign reservations must remain sequential")
    if not cost["concurrent_reservations_exceed_ceiling"]:
        raise PreflightError(
            "concurrent reservation accounting no longer demonstrates "
            "why sequential execution is required"
        )
    return {
        "ok": True,
        "forwards_per_prompt": cost["forwards_per_prompt"],
        "n_forward_equivalents": cost["n_forward_equivalents"],
        "loop_times": PRODUCTION_LOOP_TIMES,
        "checkpoint_overhead_fraction": CHECKPOINT_OVERHEAD_FRACTION,
        "proposed_function_timeout_seconds": cost[
            "proposed_function_timeout_seconds"
        ],
        "projected_usd_total": cost["projected_usd_total"],
        "sequential_peak_usd": cost["sequential_peak_usd"],
        "per_invocation_timeout_reservation_usd": cost[
            "per_invocation_timeout_reservation_usd"
        ],
        "concurrent_all_invocation_reservation_usd": cost[
            "concurrent_all_invocation_reservation_usd"
        ],
        "planning_ceiling_usd": PLANNING_CEILING_USD,
        "timeout_1800s_supported": True,
        "paid_execution_authorized": False,
    }


def ensemble_size_scan() -> dict[str, Any]:
    rows = []
    for size in (1, 2, 4, 8, 16, 32):
        rows.append(
            {
                "ensemble_size": size,
                "n_directions": n_directions(size),
                "full_campaign_forwards": N_PROMPTS * forwards_per_prompt(size),
            }
        )
    return {
        "locked_ensemble_size": EXPLORATORY_ENSEMBLE_SIZE,
        "locked_because": (
            "Size 4 is the largest power-of-two subset of the frozen 32-draw "
            "ensembles for which the full T013-T016 campaign, including identity "
            "forwards, fits the $4 planning ceiling under the locked 1,800 s "
            "function timeout."
        ),
        "rows": rows,
    }
