"""Itemized calibration-campaign expenditure, excluding locked evaluation."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_calibration.spec import (
    CHECKPOINT_OVERHEAD_FRACTION,
    FP32_RUNTIME_MULTIPLIER,
    GPU_MODEL_LOAD_SECONDS,
    GPU_SECONDS_PER_FORWARD,
    GPU_USD_PER_SECOND,
    JACOBIAN_FORWARD_EQUIVALENTS,
    N_CALIBRATION_PROMPTS,
    N_CONSTRUCTION_PROMPTS,
    N_FINITE_DIFFERENCE_CHECKS,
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
    jacobian = _stage(N_CONSTRUCTION_PROMPTS * JACOBIAN_FORWARD_EQUIVALENTS)
    verification = _stage(
        N_FINITE_DIFFERENCE_CHECKS
        * 3
        * (JACOBIAN_FORWARD_EQUIVALENTS + 2.0)
        * FP32_RUNTIME_MULTIPLIER
    )
    comparison = _stage(
        N_CALIBRATION_PROMPTS * 3 * (1 + N_PRECISION_DOSES) * FP32_RUNTIME_MULTIPLIER
    )
    magnitude = _stage(N_CALIBRATION_PROMPTS)
    stages = {
        "jacobian_construction": jacobian,
        "policy_gradient_verification": verification,
        "numerical_policy_comparison": comparison,
        "magnitude_calibration": magnitude,
    }
    projected = sum(item["projected_usd"] for item in stages.values())
    timeout = sum(item["timeout_reservation_usd"] for item in stages.values())
    return {
        "ok": True,
        "scope": "calibration_campaign_only",
        "prospective_evaluation_included": False,
        "seconds_per_forward": GPU_SECONDS_PER_FORWARD,
        "usd_per_second": GPU_USD_PER_SECOND,
        "stages": stages,
        "projected_usd_total": projected,
        "timeout_reservation_usd_total": timeout,
        "proposed_ceiling_usd": PROPOSED_CEILING_USD,
        "ceiling_covers_timeout_reservation": bool(PROPOSED_CEILING_USD >= timeout),
        "paid_execution_authorized": False,
    }
