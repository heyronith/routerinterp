"""Corrected F3 inference for the T013 analysis path.

Superiority uses a null-based paired topic sign-flip test. Equivalence uses
a paired topic interval contained in the registered bounds. A comparison
cannot be both superior and equivalent. H1 is contradicted only when every
eligible natural-range strength is equivalent to the random null.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prelaunch.inference import (
    aggregate_within_topic,
    apply_statistical_decision_table,
    equivalence_contained,
    holm_adjust,
    pattern_inference,
    signed_cosine,
)
from routerinterp.representations.ipr03_prelaunch.spec import (
    EQUIVALENCE_BOUNDS,
    INFERENCE_SEED,
    MAGNITUDE_BOOTSTRAP,
    MAGNITUDE_FLOOR,
    NATURAL_SD_STRENGTH_GRID,
)

REQUIRED_ENSEMBLES = (
    "isotropic",
    "covariance_shaped_discovery_only",
    "non_affective_semantic",
    "lexical_control_desperation",
    "lexical_control_relaxation",
)
MIN_ENSEMBLE_DIRECTIONS = 32
MIN_MAGNITUDE_TOPICS = 8
REALIZED_NORM_RELATIVE_TOLERANCE = 0.05


def validate_ensemble_membership(
    ensembles: dict[str, Any],
) -> dict[str, Any]:
    missing = [name for name in REQUIRED_ENSEMBLES if name not in ensembles]
    short = []
    for name in REQUIRED_ENSEMBLES:
        if name in missing:
            continue
        block = ensembles[name]
        count = int(block.get("n_directions") or block.get("n") or 0)
        if count < MIN_ENSEMBLE_DIRECTIONS:
            short.append(name)
    return {
        "ok": not missing and not short,
        "missing": missing,
        "below_minimum": short,
        "required": list(REQUIRED_ENSEMBLES),
        "minimum": MIN_ENSEMBLE_DIRECTIONS,
    }


def validate_realized_norm_matching(
    matches: list[dict[str, Any]],
    *,
    tolerance: float = REALIZED_NORM_RELATIVE_TOLERANCE,
) -> dict[str, Any]:
    if not matches:
        return {"ok": False, "reason": "missing_realized_norm_matches"}
    failures = []
    for index, row in enumerate(matches):
        treatment = float(row["treatment_realized_norm"])
        control = float(row["control_realized_norm"])
        if treatment <= 0:
            failures.append({"index": index, "reason": "nonpositive_treatment_norm"})
            continue
        relative = abs(control - treatment) / treatment
        if relative > tolerance or not row.get("matched_on_realized_norm", True):
            failures.append(
                {
                    "index": index,
                    "relative_error": relative,
                    "reason": "realized_norm_mismatch",
                }
            )
    return {
        "ok": not failures,
        "n_matches": len(matches),
        "failures": failures,
        "tolerance": tolerance,
        "match_on": "realized_delta_norm",
    }


def paired_topic_bootstrap_interval(
    differences: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    boots = [
        float(np.mean(rng.choice(differences, size=len(differences), replace=True)))
        for _ in range(n_bootstrap)
    ]
    low, high = np.quantile(np.asarray(boots, dtype=np.float64), [0.025, 0.975])
    return float(low), float(high)


def signflip_superiority_p(
    differences: np.ndarray,
    *,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """One-sided paired sign-flip p-value under a zero-mean null."""
    values = np.asarray(differences, dtype=np.float64)
    observed = float(np.mean(values))
    n_topics = len(values)
    if n_topics <= 16:
        total = 1 << n_topics
        masks = np.arange(total, dtype=np.uint32)[:, None]
        bits = ((masks >> np.arange(n_topics, dtype=np.uint32)) & 1).astype(
            np.float64
        )
        signs = np.where(bits > 0, 1.0, -1.0)
        means = (signs * values).mean(axis=1)
        n_ge = int(np.sum(means >= observed - 1e-15))
        return {
            "p_value": float(n_ge / total),
            "method": "exact_paired_topic_signflip",
            "n_assignments": total,
        }
    rng = np.random.Generator(np.random.PCG64(seed))
    n_ge = 0
    for _ in range(n_permutations):
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_topics)
        if float(np.mean(signs * values)) >= observed:
            n_ge += 1
    return {
        "p_value": float((1 + n_ge) / (1 + n_permutations)),
        "method": "monte_carlo_paired_topic_signflip",
        "n_assignments": n_permutations,
    }


def paired_topic_null_inference(
    affect: dict[str, float],
    control: dict[str, float],
    *,
    n_resamples: int = MAGNITUDE_BOOTSTRAP,
    seed: int = INFERENCE_SEED,
) -> dict[str, Any]:
    topics = sorted(set(affect) & set(control))
    if len(topics) < MIN_MAGNITUDE_TOPICS:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "insufficient_topic_support",
            "n_topics": len(topics),
        }
    diff = np.asarray([affect[topic] - control[topic] for topic in topics])
    if not np.isfinite(diff).all():
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "insufficient_precision",
            "n_topics": len(topics),
        }
    low, high = paired_topic_bootstrap_interval(
        diff, n_bootstrap=n_resamples, seed=seed
    )
    signflip = signflip_superiority_p(
        diff, n_permutations=n_resamples, seed=seed + 17
    )
    equivalent = equivalence_contained(low, high)
    precision_ok = bool(np.isfinite([low, high]).all() and (high - low) < 1.0)
    if not precision_ok:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "insufficient_precision",
            "n_topics": len(topics),
            "ci95_low": low,
            "ci95_high": high,
        }
    return {
        "ok": True,
        "n_topics": len(topics),
        "mean_difference": float(np.mean(diff)),
        "ci95_low": low,
        "ci95_high": high,
        "p_value": float(signflip["p_value"]),
        "p_method": signflip["method"],
        "interval_method": "paired_topic_bootstrap",
        "equivalent": equivalent,
        "topics": topics,
    }


def classify_comparison(
    interval: dict[str, Any],
    *,
    holm_rejected: bool,
    affect_mean: float,
) -> dict[str, Any]:
    if not interval.get("ok"):
        return {
            "superior": False,
            "equivalent": False,
            "status": "inconclusive",
        }
    equivalent = bool(interval["equivalent"])
    superior = bool(
        (not equivalent)
        and holm_rejected
        and float(interval["ci95_low"]) > MAGNITUDE_FLOOR
        and affect_mean >= MAGNITUDE_FLOOR
    )
    if superior and equivalent:
        raise PreflightError("superiority and equivalence classifications overlap")
    if equivalent:
        status = "equivalent"
    elif superior:
        status = "superior"
    else:
        status = "inconclusive"
    return {"superior": superior, "equivalent": equivalent, "status": status}


def magnitude_inference(
    *,
    affect_prompt_tvd: list[float],
    control_prompt_tvd: dict[str, list[float]],
    topics: list[str],
    n_resamples: int = MAGNITUDE_BOOTSTRAP,
    seed: int = INFERENCE_SEED,
    ensembles: dict[str, Any] | None = None,
    realized_matches: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    controls = dict(control_prompt_tvd)
    if "lexical_control" in controls and "lexical_control_desperation" not in controls:
        controls["lexical_control_desperation"] = controls["lexical_control"]
        controls["lexical_control_relaxation"] = controls["lexical_control"]
    membership = None
    if ensembles is not None:
        membership = validate_ensemble_membership(ensembles)
        if not membership["ok"]:
            return {
                "ok": False,
                "status": "inconclusive",
                "reason": "ensemble_membership_failed",
                "membership": membership,
            }
    matching = None
    if realized_matches is not None:
        matching = validate_realized_norm_matching(realized_matches)
        if not matching["ok"]:
            return {
                "ok": False,
                "status": "inconclusive",
                "reason": "realized_norm_matching_failed",
                "matching": matching,
            }
    missing = [name for name in REQUIRED_ENSEMBLES if name not in controls]
    if missing:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "missing_control_ensemble",
            "missing": missing,
        }
    affect = aggregate_within_topic(affect_prompt_tvd, topics)
    comparisons = {}
    p_values = {}
    for offset, name in enumerate(REQUIRED_ENSEMBLES):
        control = aggregate_within_topic(controls[name], topics)
        interval = paired_topic_null_inference(
            affect, control, n_resamples=n_resamples, seed=seed + offset
        )
        comparisons[name] = interval
        if interval.get("ok"):
            p_values[name] = float(interval["p_value"])
    if len(p_values) != len(REQUIRED_ENSEMBLES):
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "insufficient_topic_support",
            "comparisons": comparisons,
        }
    holm = holm_adjust(p_values)
    holm["family"] = list(REQUIRED_ENSEMBLES)
    affect_mean = float(np.mean(list(affect.values())))
    classified = {
        name: classify_comparison(
            comparisons[name],
            holm_rejected=bool(holm["rejected"][name]),
            affect_mean=affect_mean,
        )
        for name in REQUIRED_ENSEMBLES
    }
    exceeds = {name: classified[name]["superior"] for name in REQUIRED_ENSEMBLES}
    equivalent = {name: classified[name]["equivalent"] for name in REQUIRED_ENSEMBLES}
    return {
        "ok": True,
        "statistic": "topic_aggregated_window_tvd",
        "affect_topic_mean": affect_mean,
        "minimum_meaningful_effect": MAGNITUDE_FLOOR,
        "equivalence_bounds": list(EQUIVALENCE_BOUNDS),
        "failure_to_reject_is_not_equivalence": True,
        "superiority_requires_ci_low_above_floor": True,
        "comparisons": comparisons,
        "holm": holm,
        "classified": classified,
        "exceeds_ensemble": exceeds,
        "equivalent_to_ensemble": equivalent,
        "exceeds_every_registered_ensemble": all(exceeds.values()),
        "equivalent_to_random_null": bool(equivalent["isotropic"]),
        "membership": membership,
        "realized_norm_matching": matching,
    }


def family_magnitude_inference(
    strengths: dict[str, dict[str, Any]],
    *,
    n_resamples: int = MAGNITUDE_BOOTSTRAP,
    seed: int = INFERENCE_SEED,
) -> dict[str, Any]:
    """Holm correction over every eligible strength and registered ensemble."""
    if not strengths:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "no_eligible_natural_range_strength",
        }
    registered = {str(level) for level in NATURAL_SD_STRENGTH_GRID}
    unknown = [str(level) for level in strengths if str(level) not in registered]
    if unknown:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "unregistered_strength",
            "unknown_strengths": unknown,
        }
    per_strength = {}
    p_values = {}
    for strength, payload in strengths.items():
        result = magnitude_inference(
            affect_prompt_tvd=payload["affect_prompt_tvd"],
            control_prompt_tvd=payload["control_prompt_tvd"],
            topics=payload["topics"],
            n_resamples=n_resamples,
            seed=seed,
            ensembles=payload.get("ensembles"),
            realized_matches=payload.get("realized_matches"),
        )
        per_strength[str(strength)] = result
        if not result.get("ok"):
            return {
                "ok": False,
                "status": "inconclusive",
                "reason": result.get("reason") or "strength_inference_failed",
                "strengths": per_strength,
            }
        for name, interval in result["comparisons"].items():
            p_values[f"{strength}:{name}"] = float(interval["p_value"])
    holm = holm_adjust(p_values)
    holm["family"] = sorted(p_values)
    holm["family_size"] = len(p_values)
    for strength, result in per_strength.items():
        classified = {}
        for name, interval in result["comparisons"].items():
            key = f"{strength}:{name}"
            classified[name] = classify_comparison(
                interval,
                holm_rejected=bool(holm["rejected"][key]),
                affect_mean=float(result["affect_topic_mean"]),
            )
        result["classified"] = classified
        result["holm"] = {
            "method": "holm",
            "family": "strength_x_ensemble",
            "rejected": {
                name: bool(holm["rejected"][f"{strength}:{name}"])
                for name in REQUIRED_ENSEMBLES
            },
            "adjusted_p": {
                name: holm["adjusted_p"][f"{strength}:{name}"]
                for name in REQUIRED_ENSEMBLES
            },
        }
        result["exceeds_ensemble"] = {
            name: classified[name]["superior"] for name in REQUIRED_ENSEMBLES
        }
        result["equivalent_to_ensemble"] = {
            name: classified[name]["equivalent"] for name in REQUIRED_ENSEMBLES
        }
        result["exceeds_every_registered_ensemble"] = all(
            result["exceeds_ensemble"].values()
        )
        result["equivalent_to_random_null"] = bool(
            result["equivalent_to_ensemble"]["isotropic"]
        )
    eligible = list(per_strength)
    contradicted = all(
        per_strength[strength]["equivalent_to_random_null"] for strength in eligible
    )
    return {
        "ok": True,
        "registered_strength_grid": list(NATURAL_SD_STRENGTH_GRID),
        "eligible_strengths": eligible,
        "strengths": per_strength,
        "holm": holm,
        "equivalent_to_random_null_at_every_eligible_strength": contradicted,
        "h1_contradicted": contradicted,
    }


def router_logit_matched_secondary(
    *,
    treatment_logit_norm: float,
    control_logit_norms: list[float],
    treatment_effect: float,
    control_effects: list[float],
) -> dict[str, Any]:
    if treatment_logit_norm <= 0 or not control_logit_norms:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "missing_router_logit_support",
            "role": "secondary_geometric_analysis",
        }
    matched = [
        abs(norm - treatment_logit_norm) / treatment_logit_norm <= 0.05
        for norm in control_logit_norms
    ]
    return {
        "ok": True,
        "role": "secondary_geometric_analysis",
        "match": "equal_first_order_norm_Wr_D_delta",
        "n_controls": len(control_logit_norms),
        "n_matched": int(sum(matched)),
        "treatment_effect": float(treatment_effect),
        "matched_control_mean_effect": (
            float(np.mean([
                effect
                for effect, keep in zip(control_effects, matched, strict=True)
                if keep
            ]))
            if any(matched)
            else None
        ),
        "primary_decision_unchanged": True,
    }


def decide_family(
    family: dict[str, Any],
    pattern: dict[str, Any],
    *,
    decision_strength: str,
) -> dict[str, Any]:
    if not family.get("ok") or family.get("status") == "inconclusive":
        magnitude = {"ok": False, "status": "inconclusive"}
    else:
        magnitude = family["strengths"][decision_strength]
        if family.get("h1_contradicted"):
            magnitude = {**magnitude, "equivalent_to_random_null": True}
        else:
            magnitude = {**magnitude, "equivalent_to_random_null": False}
    mapped = dict(magnitude)
    exceeds = dict(mapped.get("exceeds_ensemble") or {})
    if "lexical_control" not in exceeds:
        exceeds["lexical_control"] = bool(
            exceeds.get("lexical_control_desperation")
            and exceeds.get("lexical_control_relaxation")
        )
        mapped["exceeds_ensemble"] = exceeds
    decision = apply_statistical_decision_table(mapped, pattern)
    if decision["decision"] not in {
        "supported",
        "generic_sensitivity",
        "inconclusive",
        "contradicted",
    }:
        raise PreflightError("decision table produced an unregistered classification")
    decision["h1_contradicted_requires_every_eligible_strength"] = True
    decision["family"] = family
    return decision


__all__ = [
    "decide_family",
    "family_magnitude_inference",
    "magnitude_inference",
    "pattern_inference",
    "router_logit_matched_secondary",
    "signed_cosine",
    "validate_ensemble_membership",
    "validate_realized_norm_matching",
]
