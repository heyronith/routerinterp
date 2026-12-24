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
    run_policy_forward,
)
from routerinterp.runtime.huginn import HuginnMinimal


def evaluate_baseline_equivalence(
    summary: dict[str, Any],
    *,
    policies: tuple[str, ...] | None = None,
    reference_policy: str = "bf16_incumbent",
) -> dict[str, Any]:
    evaluated = {}
    eligible = []
    for policy in policies or NUMERICAL_POLICIES:
        if policy not in summary:
            continue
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
        evaluated[policy] = {
            "baseline_state_cosine_ok": cosine_ok,
            "top2_identity_ok": top2_ok,
            "routing_tvd_ok": tvd_ok,
            "eligible_on_baseline_equivalence": policy_ok,
            "mean_selection_margin": row["mean_selection_margin"],
            "reference_policy": reference_policy,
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
        "policies": evaluated,
        "eligible_policies": eligible,
        "reference_policy": reference_policy,
        "routing_effects_used": False,
    }


def _summarize_policy_rows(
    rows: list[dict[str, Any]], policies: tuple[str, ...]
) -> dict[str, Any]:
    summary = {}
    for policy in policies:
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
    policies: tuple[str, ...] | None = None,
    reference_policy: str = "bf16_incumbent",
) -> dict[str, Any]:
    """Compare policies on one loaded model without cloning pretrained weights."""
    if not doses:
        raise PreflightError(
            "policy comparison requires at least one intervention dose"
        )
    active = tuple(policies or NUMERICAL_POLICIES)
    if reference_policy not in active:
        raise PreflightError(
            f"baseline reference policy {reference_policy} is unavailable"
        )
    rows = []
    fallback = np.asarray(direction, dtype=np.float64)
    policy_directions = {
        policy: np.asarray((directions or {}).get(policy, fallback), dtype=np.float64)
        for policy in active
    }
    failed_policies: dict[str, Any] = {}
    live = list(active)
    for tokens in token_batches:
        baseline = {}
        intervened: dict[float, dict[str, Any]] = {float(dose): {} for dose in doses}
        for policy in list(live):
            try:
                baseline[policy] = run_policy_forward(
                    model, tokens, policy=policy, delta=None
                )
                for dose in doses:
                    intervened[float(dose)][policy] = run_policy_forward(
                        model,
                        tokens,
                        policy=policy,
                        delta=policy_directions[policy] * float(dose),
                    )
            except Exception as exc:  # noqa: BLE001
                failed_policies[policy] = {
                    "ok": False,
                    "policy": policy,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                    "campaign_aborted": False,
                }
                live = [item for item in live if item != policy]
        if reference_policy not in baseline:
            raise PreflightError(
                f"baseline reference policy {reference_policy} failed comparison"
            )
        reference = baseline[reference_policy]
        policy_rows = {}
        for policy in live:
            if policy not in baseline:
                continue
            current = baseline[policy]
            cosines = [
                intervened[float(dose)][policy]["directional_cosine"]
                for dose in doses
            ]
            policy_rows[policy] = {
                "baseline_state_cosine_vs_bf16": _cosine(
                    current["carried_state"], reference["carried_state"]
                ),
                "baseline_routing_tvd_vs_bf16": _tvd(
                    current["routing_profile"], reference["routing_profile"]
                ),
                "baseline_top2_identity_match_vs_bf16": bool(
                    np.array_equal(
                        current["routing_profile"] > 0,
                        reference["routing_profile"] > 0,
                    )
                ),
                "mean_selection_margin": float(np.mean(current["selection_margins"])),
                "runtime_seconds": current["elapsed_seconds"],
                "intervention_cosine": float(
                    np.mean([c for c in cosines if c is not None] or [0.0])
                ),
            }
        rows.append(policy_rows)
    surviving = tuple(policy for policy in active if policy not in failed_policies)
    if not surviving or not rows:
        raise PreflightError("no numerical policy completed baseline comparison")
    return {
        "ok": True,
        "scope": "loaded_model",
        "pretrained_comparison_executed": True,
        "policies": _summarize_policy_rows(rows, surviving),
        "n_prompts": len(token_batches),
        "doses": [float(dose) for dose in doses],
        "n_intervention_doses": len(doses),
        "reference_policy": reference_policy,
        "failed_policies": failed_policies,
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
    policies: tuple[str, ...] | None = None,
    reference_policy: str = "bf16_incumbent",
) -> dict[str, Any]:
    active = tuple(policies or NUMERICAL_POLICIES)
    if reference_policy != "bf16_incumbent":
        raise PreflightError(
            "BF16 FlashAttention incumbent is the original equivalence reference"
        )
    if reference_policy not in active:
        raise PreflightError(
            "BF16 FlashAttention incumbent is required as the equivalence reference"
        )
    policy_memory: dict[str, Any] = {}
    surviving = []
    memory_failures: dict[str, Any] = {}
    for policy in active:
        reset_peak_memory()
        try:
            run_policy_forward(model, token_batches[0], policy=policy, delta=None)
            policy_memory[policy] = measure_peak_memory()
            surviving.append(policy)
        except Exception as exc:  # noqa: BLE001
            memory_failures[policy] = {
                "ok": False,
                "policy": policy,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "campaign_aborted": False,
            }
    if not surviving:
        raise PreflightError("no numerical policy completed memory measurement")
    active = tuple(surviving)
    if reference_policy not in active:
        raise PreflightError(
            "BF16 FlashAttention incumbent is required as the equivalence reference"
        )
    comparison = compare_policies_on_loaded_model(
        model,
        token_batches,
        direction,
        doses=tuple(doses or ((dose,) if not pretrained else POLICY_COMPARISON_DOSES)),
        directions=directions,
        policies=active,
        reference_policy=reference_policy,
    )
    memory = measure_peak_memory()
    equivalence = evaluate_baseline_equivalence(
        comparison["policies"],
        policies=active,
        reference_policy=reference_policy,
    )
    memory_ok = all(
        row.get("within_limit") is not False for row in policy_memory.values()
    )
    return {
        "ok": True,
        "scope": comparison["scope"],
        "pretrained_comparison_executed": bool(pretrained),
        "policies": comparison["policies"],
        "baseline_equivalence": equivalence,
        "peak_memory": memory,
        "policy_peak_memory": policy_memory,
        "memory_eligible": memory_ok,
        "routing_effects_used_for_policy_selection": False,
        "higher_precision_assumed_to_resolve_p2f1": False,
        "reference_policy": reference_policy,
        "failed_policies": {
            **memory_failures,
            **(comparison.get("failed_policies") or {}),
        },
    }
