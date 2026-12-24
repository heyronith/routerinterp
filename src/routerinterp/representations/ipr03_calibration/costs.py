"""Itemized calibration-campaign expenditure, excluding locked evaluation."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_calibration.spec import (
    CHECKPOINT_OVERHEAD_FRACTION,
    FP32_RUNTIME_MULTIPLIER,
    GPU_MODEL_LOAD_SECONDS,
    GPU_SCALEDOWN_WINDOW_SECONDS,
    GPU_SECONDS_PER_FORWARD,
    GPU_STARTUP_OVERHEAD_SECONDS,
    GPU_TIMEOUT_SECONDS,
    GPU_USD_PER_SECOND,
    JACOBIAN_FORWARD_EQUIVALENTS,
    N_CALIBRATION_PROMPTS,
    N_CONSTRUCTION_PROMPTS,
    N_FINITE_DIFFERENCE_CHECKS,
    N_NUMERICAL_POLICIES,
    N_PRECISION_DOSES,
    PROPOSED_CEILING_USD,
    TIMEOUT_MULTIPLIER,
)


def _usd(seconds: float) -> float:
    return float(seconds * GPU_USD_PER_SECOND)


def _stage(n_forwards: float, n_invocations: int = 1) -> dict[str, Any]:
    compute = float(n_forwards) * GPU_SECONDS_PER_FORWARD
    load = float(n_invocations) * GPU_MODEL_LOAD_SECONDS
    wall = (compute + load) * (1.0 + CHECKPOINT_OVERHEAD_FRACTION)
    timeout = wall * TIMEOUT_MULTIPLIER
    return {
        "n_forward_equivalents": float(n_forwards),
        "n_invocations": int(n_invocations),
        "projected_wall_seconds": wall,
        "projected_usd": _usd(wall),
        "timeout_reservation_usd": _usd(timeout),
    }


def calibration_cost_estimate() -> dict[str, Any]:
    jacobian = _stage(
        N_CONSTRUCTION_PROMPTS * JACOBIAN_FORWARD_EQUIVALENTS * N_NUMERICAL_POLICIES
    )
    verification = _stage(
        N_FINITE_DIFFERENCE_CHECKS
        * N_NUMERICAL_POLICIES
        * (JACOBIAN_FORWARD_EQUIVALENTS + 2.0)
        * FP32_RUNTIME_MULTIPLIER
    )
    comparison = _stage(
        N_CALIBRATION_PROMPTS
        * N_NUMERICAL_POLICIES
        * (1 + N_PRECISION_DOSES)
        * FP32_RUNTIME_MULTIPLIER
    )
    magnitude = _stage(N_CALIBRATION_PROMPTS * N_NUMERICAL_POLICIES)
    stages = {
        "jacobian_construction": jacobian,
        "policy_gradient_verification": verification,
        "numerical_policy_comparison": comparison,
        "magnitude_calibration": magnitude,
    }
    projected = sum(item["projected_usd"] for item in stages.values())
    planned_timeout = sum(item["timeout_reservation_usd"] for item in stages.values())
    actual_timeout_seconds = (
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
    return {
        "ok": True,
        "scope": "calibration_campaign_only",
        "prospective_evaluation_included": False,
        "seconds_per_forward": GPU_SECONDS_PER_FORWARD,
        "usd_per_second": GPU_USD_PER_SECOND,
        "stages": stages,
        "projected_usd_total": projected,
        "planned_timeout_reservation_usd": planned_timeout,
        "actual_timeout_seconds": actual_timeout_seconds,
        "actual_timeout_reservation_usd": actual_timeout_usd,
        "timeout_reservation_usd_total": timeout,
        "timeout_reservation_source": timeout_source,
        "proposed_ceiling_usd": PROPOSED_CEILING_USD,
        "ceiling_covers_timeout_reservation": bool(PROPOSED_CEILING_USD >= timeout),
        "paid_execution_authorized": False,
    }
