"""Numerical-policy comparison with explicit baseline-equivalence gates."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_calibration.numerical import (
    measure_peak_memory,
    reset_peak_memory,
)
from routerinterp.representations.ipr03_calibration.spec import (
    BASELINE_ROUTING_TVD_MAX,
    BASELINE_STATE_COSINE_MIN,
    BASELINE_TOP2_MATCH_MIN,
    NUMERICAL_POLICIES,
    POLICY_COMPARISON_DOSES,
)
from routerinterp.representations.ipr03_remediation.precision import (
    _cosine,
    _tvd,
    compare_policies_on_fixture,
    run_policy_forward,
)
from routerinterp.runtime.huginn import HuginnMinimal


def evaluate_baseline_equivalence(summary: dict[str, Any]) -> dict[str, Any]:
    policies = {}
    eligible = []
    for policy in NUMERICAL_POLICIES:
        row = summary[policy]
        cosine_ok = (
            float(row["mean_baseline_state_cosine_vs_bf16"])
            >= BASELINE_STATE_COSINE_MIN
        )
        top2_ok = (
            float(row["top2_identity_match_rate_vs_bf16"]) >= BASELINE_TOP2_MATCH_MIN
        )
        tvd_ok = float(row["mean_baseline_routing_tvd_vs_bf16"]) <= (
            BASELINE_ROUTING_TVD_MAX
        )
        policy_ok = bool(cosine_ok and top2_ok and tvd_ok)
        policies[policy] = {
            "baseline_state_cosine_ok": cosine_ok,
            "top2_identity_ok": top2_ok,
            "routing_tvd_ok": tvd_ok,
            "eligible_on_baseline_equivalence": policy_ok,
            "mean_selection_margin": row["mean_selection_margin"],
        }
        if policy_ok:
            eligible.append(policy)
    return {
        "ok": True,
        "thresholds": {
            "baseline_state_cosine_min": BASELINE_STATE_COSINE_MIN,
            "baseline_top2_match_min": BASELINE_TOP2_MATCH_MIN,
            "baseline_routing_tvd_max": BASELINE_ROUTING_TVD_MAX,
        },
        "policies": policies,
        "eligible_policies": eligible,
        "routing_effects_used": False,
    }


def _summarize_policy_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for policy in NUMERICAL_POLICIES:
        summary[policy] = {
            "mean_baseline_state_cosine_vs_bf16": float(
                np.mean([row[policy]["baseline_state_cosine_vs_bf16"] for row in rows])
            ),
            "mean_baseline_routing_tvd_vs_bf16": float(
                np.mean([row[policy]["baseline_routing_tvd_vs_bf16"] for row in rows])
            ),
            "top2_identity_match_rate_vs_bf16": float(
                np.mean(
                    [
                        float(row[policy]["baseline_top2_identity_match_vs_bf16"])
                        for row in rows
                    ]
                )
            ),
            "mean_selection_margin": float(
                np.mean([row[policy]["mean_selection_margin"] for row in rows])
            ),
            "mean_runtime_seconds": float(
                np.mean([row[policy]["runtime_seconds"] for row in rows])
            ),
            "mean_intervention_cosine": float(
                np.mean([row[policy]["intervention_cosine"] for row in rows])
            ),
        }
    return summary


def compare_policies_on_loaded_model(
    model: HuginnMinimal,
    token_batches: list[Any],
    direction: np.ndarray,
    *,
    doses: tuple[float, ...],
    directions: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compare policies on one loaded model without cloning pretrained weights."""
    if not doses:
        raise PreflightError(
            "policy comparison requires at least one intervention dose"
        )
    rows = []
    fallback = np.asarray(direction, dtype=np.float64)
    policy_directions = {
        policy: np.asarray((directions or {}).get(policy, fallback), dtype=np.float64)
        for policy in NUMERICAL_POLICIES
    }
    for tokens in token_batches:
        baseline = {
            policy: run_policy_forward(model, tokens, policy=policy, delta=None)
            for policy in NUMERICAL_POLICIES
        }
        intervened = {
            float(dose): {
                policy: run_policy_forward(
                    model,
                    tokens,
                    policy=policy,
                    delta=policy_directions[policy] * float(dose),
                )
                for policy in NUMERICAL_POLICIES
            }
            for dose in doses
        }
        bf16 = baseline["bf16_incumbent"]
        policy_rows = {}
        for policy in NUMERICAL_POLICIES:
            current = baseline[policy]
            cosines = [
                intervened[float(dose)][policy]["directional_cosine"]
                for dose in doses
            ]
            policy_rows[policy] = {
                "baseline_state_cosine_vs_bf16": _cosine(
                    current["carried_state"], bf16["carried_state"]
                ),
                "baseline_routing_tvd_vs_bf16": _tvd(
                    current["routing_profile"], bf16["routing_profile"]
                ),
                "baseline_top2_identity_match_vs_bf16": bool(
                    np.array_equal(
                        current["routing_profile"] > 0, bf16["routing_profile"] > 0
                    )
                ),
                "mean_selection_margin": float(np.mean(current["selection_margins"])),
                "runtime_seconds": current["elapsed_seconds"],
                "intervention_cosine": float(
                    np.mean([c for c in cosines if c is not None] or [0.0])
                ),
            }
        rows.append(policy_rows)
    return {
        "ok": True,
        "scope": "loaded_model",
        "pretrained_comparison_executed": True,
        "policies": _summarize_policy_rows(rows),
        "n_prompts": len(token_batches),
        "doses": [float(dose) for dose in doses],
        "n_intervention_doses": len(doses),
    }


def compare_numerical_policies(
    model: HuginnMinimal,
    token_batches: list[Any],
    direction: np.ndarray,
    *,
    dose: float,
    pretrained: bool = False,
    doses: tuple[float, ...] | None = None,
    directions: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    reset_peak_memory()
    if pretrained:
        comparison = compare_policies_on_loaded_model(
            model,
            token_batches,
            direction,
            doses=tuple(doses or POLICY_COMPARISON_DOSES),
            directions=directions,
        )
    else:
        comparison = compare_policies_on_fixture(
            model, token_batches, direction, dose=dose
        )
        comparison = {
            **comparison,
            "policies": comparison["policies"],
        }
    memory = measure_peak_memory()
    equivalence = evaluate_baseline_equivalence(comparison["policies"])
    memory_ok = memory["within_limit"]
    return {
        "ok": True,
        "scope": comparison["scope"],
        "pretrained_comparison_executed": bool(pretrained),
        "policies": comparison["policies"],
        "baseline_equivalence": equivalence,
        "peak_memory": memory,
        "memory_eligible": memory_ok,
        "routing_effects_used_for_policy_selection": False,
        "higher_precision_assumed_to_resolve_p2f1": False,
    }
