"""Itemized prospective-evaluation expenditure."""

from __future__ import annotations

import math
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prospective.spec import (
    CHECKPOINT_OVERHEAD_FRACTION,
    GPU_MODEL_LOAD_SECONDS,
    GPU_SCALEDOWN_WINDOW_SECONDS,
    GPU_SECONDS_PER_FORWARD,
    GPU_STARTUP_OVERHEAD_SECONDS,
    GPU_TIMEOUT_SECONDS,
    GPU_USD_PER_SECOND,
    N_ABCD_CONDITIONS,
    N_DIRECTIONS_PER_DOSE,
    N_PREFLIGHT_PERTURBATIONS,
    N_PROMPTS_PER_INVOCATION,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    N_REGISTERED_DOSES,
    PROPOSED_CEILING_USD,
    TIMEOUT_MULTIPLIER,
)
from routerinterp.representations.ipr03_r1.spec import RUNTIME_TIMEOUT_FRACTION_MAX


def _usd(seconds: float) -> float:
    return float(seconds * GPU_USD_PER_SECOND)


def n_evaluation_invocations() -> int:
    return int(
        math.ceil(N_PROSPECTIVE_EVALUATION_PROMPTS / N_PROMPTS_PER_INVOCATION)
    )


def _invocation_stage(n_prompts: int) -> dict[str, Any]:
    n_forwards = (
        float(n_prompts)
        * float(N_REGISTERED_DOSES)
        * float(N_DIRECTIONS_PER_DOSE)
        * float(N_ABCD_CONDITIONS)
    )
    compute = n_forwards * GPU_SECONDS_PER_FORWARD
    wall = (compute + GPU_MODEL_LOAD_SECONDS) * (1.0 + CHECKPOINT_OVERHEAD_FRACTION)
    timeout = wall * TIMEOUT_MULTIPLIER
    return {
        "n_prompts": int(n_prompts),
        "n_forward_equivalents": n_forwards,
        "projected_wall_seconds": wall,
        "projected_usd": _usd(wall),
        "timeout_reservation_usd": _usd(timeout),
        "timeout_fraction": wall / float(GPU_TIMEOUT_SECONDS),
        "within_50_percent_timeout": bool(
            wall <= float(GPU_TIMEOUT_SECONDS) * float(RUNTIME_TIMEOUT_FRACTION_MAX)
        ),
    }


def _preflight_stage() -> dict[str, Any]:
    n_forwards = float(N_PROSPECTIVE_EVALUATION_PROMPTS)
    compute = n_forwards * GPU_SECONDS_PER_FORWARD
    wall = (compute + GPU_MODEL_LOAD_SECONDS) * (1.0 + CHECKPOINT_OVERHEAD_FRACTION)
    timeout = wall * TIMEOUT_MULTIPLIER
    return {
        "n_prompts": N_PROSPECTIVE_EVALUATION_PROMPTS,
        "n_forward_equivalents": n_forwards,
        "n_numerical_perturbations": N_PREFLIGHT_PERTURBATIONS,
        "projected_wall_seconds": wall,
        "projected_usd": _usd(wall),
        "timeout_reservation_usd": _usd(timeout),
        "timeout_fraction": wall / float(GPU_TIMEOUT_SECONDS),
        "within_50_percent_timeout": bool(
            wall <= float(GPU_TIMEOUT_SECONDS) * float(RUNTIME_TIMEOUT_FRACTION_MAX)
        ),
        "within_one_invocation_reservation": True,
    }


def prospective_cost_estimate() -> dict[str, Any]:
    n_eval_invocations = n_evaluation_invocations()
    n_invocations = n_eval_invocations + 1
    full = n_eval_invocations * N_PROMPTS_PER_INVOCATION
    remainder = N_PROSPECTIVE_EVALUATION_PROMPTS - (
        (n_eval_invocations - 1) * N_PROMPTS_PER_INVOCATION
    )
    preflight = _preflight_stage()
    invocations = []
    for index in range(n_eval_invocations):
        n_prompts = (
            remainder
            if index == n_eval_invocations - 1
            and full != N_PROSPECTIVE_EVALUATION_PROMPTS
            else N_PROMPTS_PER_INVOCATION
        )
        invocations.append(
            {
                "invocation_index": index,
                **_invocation_stage(n_prompts),
            }
        )
    projected = float(preflight["projected_usd"]) + sum(
        item["projected_usd"] for item in invocations
    )
    planned_timeout = float(preflight["timeout_reservation_usd"]) + sum(
        item["timeout_reservation_usd"] for item in invocations
    )
    actual_timeout_seconds = float(n_invocations) * (
        float(GPU_TIMEOUT_SECONDS)
        + float(GPU_STARTUP_OVERHEAD_SECONDS)
        + float(GPU_SCALEDOWN_WINDOW_SECONDS)
    )
    actual_timeout_usd = _usd(actual_timeout_seconds)
    timeout = max(planned_timeout, actual_timeout_usd)
    timeout_source = (
        "planned_timeout_multiplier"
        if planned_timeout >= actual_timeout_usd
        else "modal_function_timeout_plus_startup_and_scaledown"
    )
    modal_timeout_seconds = (
        float(GPU_TIMEOUT_SECONDS)
        + float(GPU_STARTUP_OVERHEAD_SECONDS)
        + float(GPU_SCALEDOWN_WINDOW_SECONDS)
    )
    per_invocation_reservation = _usd(modal_timeout_seconds)
    sequential_peak = (
        projected
        - float(invocations[-1]["projected_usd"])
        + per_invocation_reservation
    )
    preflight["within_one_invocation_reservation"] = bool(
        float(preflight["timeout_reservation_usd"]) <= per_invocation_reservation
        or float(preflight["projected_usd"]) <= per_invocation_reservation
    )
    ceiling = float(PROPOSED_CEILING_USD)
    n_forwards = (
        N_PROSPECTIVE_EVALUATION_PROMPTS
        * N_REGISTERED_DOSES
        * N_DIRECTIONS_PER_DOSE
        * N_ABCD_CONDITIONS
    )
    if not preflight["within_50_percent_timeout"] or not all(
        item["within_50_percent_timeout"] for item in invocations
    ):
        raise PreflightError(
            "prospective invocation wall projection exceeds 50% of the GPU timeout"
        )
    if not preflight["within_one_invocation_reservation"]:
        raise PreflightError(
            "numerical preflight exceeds one invocation reservation"
        )
    return {
        "ok": True,
        "scope": "prospective_positive_control_only",
        "calibration_already_settled": True,
        "seconds_per_forward": GPU_SECONDS_PER_FORWARD,
        "usd_per_second": GPU_USD_PER_SECOND,
        "n_prompts": N_PROSPECTIVE_EVALUATION_PROMPTS,
        "n_doses": N_REGISTERED_DOSES,
        "n_directions_per_dose": N_DIRECTIONS_PER_DOSE,
        "n_conditions": N_ABCD_CONDITIONS,
        "n_forward_equivalents": n_forwards,
        "n_evaluation_invocations": n_eval_invocations,
        "n_invocations": n_invocations,
        "n_prompts_per_invocation": N_PROMPTS_PER_INVOCATION,
        "preflight": preflight,
        "invocations": invocations,
        "projected_usd_total": projected,
        "preflight_included_in_ceiling": True,
        "planned_timeout_reservation_usd": planned_timeout,
        "actual_timeout_seconds": actual_timeout_seconds,
        "actual_timeout_reservation_usd": actual_timeout_usd,
        "timeout_reservation_usd_total": timeout,
        "timeout_reservation_source": timeout_source,
        "per_invocation_timeout_reservation_usd": per_invocation_reservation,
        "reservation_model": "sequential_one_invocation_at_a_time",
        "sequential_peak_usd": sequential_peak,
        "simultaneous_timeout_reservation_usd": timeout,
        "proposed_ceiling_usd": ceiling,
        "ceiling_covers_timeout_reservation": bool(ceiling >= sequential_peak),
        "ceiling_covers_projected_total": bool(ceiling >= projected),
        "ceiling_covers_sequential_peak": bool(ceiling >= sequential_peak),
        "paid_execution_authorized": False,
        "runtime_timeout_fraction_max": RUNTIME_TIMEOUT_FRACTION_MAX,
        "itemization": (
            f"{N_PROSPECTIVE_EVALUATION_PROMPTS} evaluation prompts x "
            f"{N_REGISTERED_DOSES} frozen doses x "
            f"{N_DIRECTIONS_PER_DOSE} directions x "
            f"{N_ABCD_CONDITIONS} A-D conditions, split across "
            "one numerical-preflight invocation covering 48 condition-A "
            f"forwards and {N_PREFLIGHT_PERTURBATIONS} perturbations, then "
            f"{n_eval_invocations} evaluation GPU invocations of at most "
            f"{N_PROMPTS_PER_INVOCATION} prompts"
        ),
    }
