"""F3 magnitude and pattern inference from statistical outcomes."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.ipr03_prelaunch.spec import (
    EQUIVALENCE_BOUNDS,
    INFERENCE_SEED,
    MAGNITUDE_BOOTSTRAP,
    MAGNITUDE_FLOOR,
    MIN_PATTERN_TOPICS,
    PATTERN_BOOTSTRAP,
)


def signed_cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(np.dot(a, b) / (na * nb))


def aggregate_within_topic(
    values: list[float] | np.ndarray,
    topics: list[str],
) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for value, topic in zip(values, topics, strict=True):
        grouped.setdefault(str(topic), []).append(float(value))
    return {topic: float(np.mean(items)) for topic, items in grouped.items()}


def paired_topic_interval(
    affect: dict[str, float],
    control: dict[str, float],
    *,
    n_bootstrap: int = MAGNITUDE_BOOTSTRAP,
    seed: int = INFERENCE_SEED,
) -> dict[str, Any]:
    topics = sorted(set(affect) & set(control))
    if len(topics) < 2:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "insufficient_topic_support",
            "n_topics": len(topics),
        }
    diff = np.asarray([affect[t] - control[t] for t in topics], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    boots = []
    for _ in range(n_bootstrap):
        sample = rng.choice(diff, size=len(diff), replace=True)
        boots.append(float(np.mean(sample)))
    arr = np.asarray(boots, dtype=np.float64)
    low, high = np.quantile(arr, [0.025, 0.975])
    # One-sided paired topic bootstrap p for superiority of affect over control.
    p_value = float((1 + np.sum(arr <= 0.0)) / (1 + len(arr)))
    return {
        "ok": True,
        "n_topics": len(topics),
        "mean_difference": float(np.mean(diff)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value": p_value,
        "topics": topics,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, Any]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    rejected = {}
    running = 0.0
    stop = False
    for rank, (name, p_value) in enumerate(items, start=1):
        holm_p = min(1.0, (m - rank + 1) * float(p_value))
        running = max(running, holm_p)
        adjusted[name] = running
        if stop or running > 0.05:
            rejected[name] = False
            stop = True
        else:
            rejected[name] = True
    return {"adjusted_p": adjusted, "rejected": rejected, "method": "holm"}


def equivalence_contained(
    ci_low: float,
    ci_high: float,
    bounds: tuple[float, float] = EQUIVALENCE_BOUNDS,
) -> bool:
    return float(ci_low) >= float(bounds[0]) and float(ci_high) <= float(bounds[1])


def magnitude_inference(
    *,
    affect_prompt_tvd: list[float],
    control_prompt_tvd: dict[str, list[float]],
    topics: list[str],
    n_bootstrap: int = MAGNITUDE_BOOTSTRAP,
    seed: int = INFERENCE_SEED,
) -> dict[str, Any]:
    required = (
        "isotropic",
        "covariance_shaped_discovery_only",
        "non_affective_semantic",
        "lexical_control",
    )
    missing = [name for name in required if name not in control_prompt_tvd]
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
    for offset, name in enumerate(required):
        control = aggregate_within_topic(control_prompt_tvd[name], topics)
        interval = paired_topic_interval(
            affect, control, n_bootstrap=n_bootstrap, seed=seed + offset
        )
        comparisons[name] = interval
        if interval.get("ok"):
            p_values[name] = float(interval["p_value"])
    if len(p_values) != len(required):
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "insufficient_topic_support",
            "comparisons": comparisons,
        }
    holm = holm_adjust(p_values)
    affect_mean = float(np.mean(list(affect.values())))
    exceeds = {}
    equivalent = {}
    for name, interval in comparisons.items():
        exceeds[name] = bool(
            holm["rejected"][name]
            and float(interval["ci95_low"]) > 0.0
            and affect_mean >= MAGNITUDE_FLOOR
        )
        equivalent[name] = equivalence_contained(
            float(interval["ci95_low"]), float(interval["ci95_high"])
        )
    return {
        "ok": True,
        "statistic": "topic_aggregated_window_tvd",
        "affect_topic_mean": affect_mean,
        "minimum_meaningful_effect": MAGNITUDE_FLOOR,
        "equivalence_bounds": list(EQUIVALENCE_BOUNDS),
        "failure_to_reject_is_not_equivalence": True,
        "comparisons": comparisons,
        "holm": holm,
        "exceeds_ensemble": exceeds,
        "equivalent_to_ensemble": equivalent,
        "exceeds_every_registered_ensemble": all(exceeds.values()),
        "equivalent_to_random_null": bool(equivalent["isotropic"]),
    }


def pattern_inference(
    *,
    affect_topic_shifts: dict[str, np.ndarray],
    discriminant_topic_shifts: dict[str, np.ndarray],
    random_topic_shifts: list[dict[str, np.ndarray]],
    natural_target: np.ndarray | None,
    n_bootstrap: int = PATTERN_BOOTSTRAP,
    seed: int = INFERENCE_SEED,
) -> dict[str, Any]:
    if natural_target is None:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "missing_natural_target",
        }
    target = np.asarray(natural_target, dtype=np.float64)
    if float(np.linalg.norm(target)) == 0.0:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "zero_norm_target",
        }
    if not random_topic_shifts:
        topics: list[str] = []
    else:
        shared = set(affect_topic_shifts) & set(discriminant_topic_shifts)
        for item in random_topic_shifts:
            shared &= set(item)
        topics = sorted(shared)
    if len(topics) < MIN_PATTERN_TOPICS or not random_topic_shifts:
        return {
            "ok": False,
            "status": "inconclusive",
            "reason": "missing_support",
            "n_topics": len(topics),
        }

    def _topic_cosine(shifts: dict[str, np.ndarray], topic: str) -> float | None:
        return signed_cosine(shifts[topic], target)

    affect_cos = []
    disc_cos = []
    for topic in topics:
        left = _topic_cosine(affect_topic_shifts, topic)
        right = _topic_cosine(discriminant_topic_shifts, topic)
        if left is None or right is None:
            return {
                "ok": False,
                "status": "inconclusive",
                "reason": "zero_norm_shift",
                "topic": topic,
            }
        affect_cos.append(left)
        disc_cos.append(right)
    random_means = []
    for ensemble_member in random_topic_shifts:
        values = []
        for topic in topics:
            value = _topic_cosine(ensemble_member, topic)
            if value is None:
                return {
                    "ok": False,
                    "status": "inconclusive",
                    "reason": "zero_norm_random_shift",
                }
            values.append(value)
        random_means.append(float(np.mean(values)))

    affect_arr = np.asarray(affect_cos, dtype=np.float64)
    disc_arr = np.asarray(disc_cos, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    affect_boots = []
    superiority_disc = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(topics), size=len(topics))
        affect_boots.append(float(np.mean(affect_arr[idx])))
        superiority_disc.append(float(np.mean(affect_arr[idx] - disc_arr[idx])))
    affect_ci = np.quantile(affect_boots, [0.025, 0.975])
    disc_ci = np.quantile(superiority_disc, [0.025, 0.975])
    random_reference = float(np.mean(random_means))
    # Superiority over random uses the random-control reference distribution.
    random_p = float(
        (1 + np.sum(np.asarray(random_means) >= float(np.mean(affect_arr))))
        / (1 + len(random_means))
    )
    positive = bool(float(affect_ci[0]) > 0.0)
    superior_to_discriminant = bool(float(disc_ci[0]) > 0.0)
    superior_to_random = bool(
        random_p <= 0.05 and float(np.mean(affect_arr)) > random_reference
    )
    precision_ok = len(topics) >= MIN_PATTERN_TOPICS and np.isfinite(affect_ci).all()
    if not precision_ok:
        status = "inconclusive"
        reason = "insufficient_precision"
    elif positive and superior_to_discriminant and superior_to_random:
        status = "supported_pattern"
        reason = "positive_correspondence_and_superiority"
    else:
        status = "not_supported"
        reason = "correspondence_or_superiority_not_established"
    return {
        "ok": True,
        "status": status,
        "reason": reason,
        "metric": "baseline_centered_signed_expert_mass_shift",
        "correspondence": "signed_cosine",
        "n_topics": len(topics),
        "affect_cosine_mean": float(np.mean(affect_arr)),
        "affect_cosine_ci95": [float(affect_ci[0]), float(affect_ci[1])],
        "discriminant_cosine_mean": float(np.mean(disc_arr)),
        "affect_minus_discriminant_ci95": [float(disc_ci[0]), float(disc_ci[1])],
        "random_reference_mean": random_reference,
        "random_reference_p": random_p,
        "positive_correspondence": positive,
        "superior_to_discriminant": superior_to_discriminant,
        "superior_to_random": superior_to_random,
        "natural_target_frozen": True,
        "unregistered_thresholds_used": False,
    }


def apply_statistical_decision_table(
    magnitude: dict[str, Any],
    pattern: dict[str, Any],
) -> dict[str, Any]:
    if (
        not magnitude.get("ok")
        or magnitude.get("status") == "inconclusive"
        or not pattern.get("ok")
        or pattern.get("status") == "inconclusive"
    ):
        decision = "inconclusive"
    elif magnitude.get("equivalent_to_random_null"):
        decision = "contradicted"
    elif (
        magnitude.get("exceeds_every_registered_ensemble")
        and pattern.get("status") == "supported_pattern"
    ):
        decision = "supported"
    elif magnitude.get("exceeds_ensemble", {}).get("isotropic") and not (
        magnitude.get("exceeds_ensemble", {}).get("lexical_control")
        and magnitude.get("exceeds_ensemble", {}).get("non_affective_semantic")
    ):
        decision = "generic_sensitivity"
    else:
        decision = "inconclusive"
    return {
        "ok": True,
        "decision": decision,
        "decision_basis": "statistical_outcomes",
        "point_estimates_alone_insufficient": True,
        "magnitude": magnitude,
        "pattern": pattern,
    }
