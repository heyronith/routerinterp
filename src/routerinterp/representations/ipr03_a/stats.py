"""Exploratory topic-level uncertainty. No confirmatory significance claims."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.spec import (
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
)
from routerinterp.representations.ipr03_r4.engineering_model import student_t_critical


def within_topic_means(
    values: list[float],
    topics: list[str],
) -> dict[str, float]:
    if len(values) != len(topics):
        raise PreflightError("topic labels do not match measurement length")
    grouped: dict[str, list[float]] = {}
    for value, topic in zip(values, topics, strict=True):
        grouped.setdefault(str(topic), []).append(float(value))
    return {topic: float(np.mean(rows)) for topic, rows in grouped.items()}


def topic_student_t_interval(topic_values: list[float]) -> dict[str, Any]:
    array = np.asarray(topic_values, dtype=np.float64)
    n = int(array.size)
    if n < 2:
        raise PreflightError(
            "topic-level Student-t intervals require at least two topics"
        )
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    se = sd / float(np.sqrt(n))
    crit = float(student_t_critical(n))
    half = crit * se
    return {
        "n_topics": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "critical_value": crit,
        "low": mean - half,
        "high": mean + half,
        "method": "topic_level_student_t_95",
        "confirmatory_significance_claimed": False,
    }


def topic_bootstrap_interval(
    topic_values: list[float],
    *,
    seed: int = BOOTSTRAP_SEED,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    array = np.asarray(topic_values, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    draws = []
    n = int(array.size)
    for _ in range(int(n_bootstrap)):
        sample = rng.choice(array, size=n, replace=True)
        draws.append(float(sample.mean()))
    low, high = np.percentile(np.asarray(draws), [2.5, 97.5])
    return {
        "n_topics": n,
        "mean": float(array.mean()),
        "low": float(low),
        "high": float(high),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "method": "topic_bootstrap_sensitivity_only",
        "primary_uncertainty": False,
    }


def draw_level_contrasts(
    treatment: float,
    draws: list[float],
) -> dict[str, Any]:
    values = [float(x) for x in draws]
    if not values:
        raise PreflightError("draw-level contrasts require at least one control draw")
    array = np.asarray(values, dtype=np.float64)
    contrasts = [float(treatment) - value for value in values]
    return {
        "treatment": float(treatment),
        "draws": values,
        "draw_contrasts": contrasts,
        "family_min": float(array.min()),
        "family_max": float(array.max()),
        "family_mean": float(array.mean()),
        "family_range": float(array.max() - array.min()),
        "draw_level_sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "tail_rank_claimed": False,
    }


def aggregate_topic_contrast(
    prompt_values: list[float],
    topics: list[str],
) -> dict[str, Any]:
    means = within_topic_means(prompt_values, topics)
    ordered = [means[key] for key in sorted(means)]
    primary = topic_student_t_interval(ordered)
    sensitivity = topic_bootstrap_interval(ordered)
    return {
        "topic_means": means,
        "primary": primary,
        "bootstrap_sensitivity": sensitivity,
        "confirmatory_significance_claimed": False,
        "tail_rank_claimed": False,
    }
