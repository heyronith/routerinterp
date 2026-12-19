"""Paired reproducibility metrics and acceptance decisions for T011-R2-A-R1."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from routerinterp.representations.t011_r1.linear import auroc, cosine
from routerinterp.representations.t011_r2.spec import ACCEPTANCE_CRITERIA

Decision = Literal["pass", "fail", "inconclusive"]


def paired_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(cosine(a, b))


def paired_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Assign average ranks for ties (1-based ranks, midrank for ties)."""
    values = np.asarray(values, dtype=float)
    n = values.size
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        # Ranks are 1-based; average for the tied block.
        avg = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float | None:
    """Tie-aware Spearman correlation using average ranks."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 3:
        return None
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3:
        return None
    rx = _average_ranks(x[finite])
    ry = _average_ranks(y[finite])
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom <= 0:
        return None
    return float((rx * ry).sum() / denom)


# Frozen aggregation estimand: topic-clustered bootstrap of the *median*
# of record-level (or iteration-aggregated) values. Do not change silently.
BOOTSTRAP_ESTIMAND = "topic_clustered_median"
# Projection gate estimand (IER-01-R1-N1 clarification): median across
# iterations of the global tie-aware Spearman of paired projections, with
# topic-clustered bootstrap that recomputes that statistic each replicate.
PROJECTION_BOOTSTRAP_ESTIMAND = (
    "topic_clustered_median_of_per_iteration_global_spearman"
)


def topic_clustered_bootstrap_median(
    values: np.ndarray,
    topics: list[str],
    *,
    seed: int,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Bootstrap medians by resampling topics; pairs share a topic stay together.

    Estimand: the median of the supplied record-level values, with uncertainty
    from topic-clustered resampling (paired records sharing a topic stay
    together). Matches AGGREGATION_RULES bootstrap policy.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    values = np.asarray(values, dtype=float)
    topic_array = np.asarray(topics)
    unique = sorted(set(topics))
    index = {topic: np.flatnonzero(topic_array == topic) for topic in unique}
    finite = np.isfinite(values)
    observed = float(np.median(values[finite])) if finite.any() else None
    stats: list[float] = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[str(t)] for t in sampled])
        keep = finite[idx]
        if not keep.any():
            continue
        stats.append(float(np.median(values[idx][keep])))
    arr = np.asarray(stats, dtype=float)
    return {
        "n_bootstrap": int(arr.size),
        "n_bootstrap_requested": int(n_bootstrap),
        "n_topics": len(unique),
        "estimand": BOOTSTRAP_ESTIMAND,
        "statistic": "median",
        "clustering": "topic",
        "observed_median": observed,
        "mean": float(arr.mean()) if arr.size else None,
        "ci95_low": float(np.quantile(arr, 0.025)) if arr.size else None,
        "ci95_high": float(np.quantile(arr, 0.975)) if arr.size else None,
        "ci95_width": (
            float(np.quantile(arr, 0.975) - np.quantile(arr, 0.025))
            if arr.size
            else None
        ),
        "seed": seed,
    }


def median_per_iteration_global_spearman(
    left: np.ndarray,
    right: np.ndarray,
) -> float | None:
    """Frozen projection statistic: median over iterations of global Spearman."""
    summary = per_iteration_global_spearman_summary(left, right)
    return summary["observed_median"]


def per_iteration_global_spearman_summary(
    left: np.ndarray,
    right: np.ndarray,
) -> dict[str, Any]:
    """Report defined-iteration counts with the frozen median-of-Spearman estimand."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("left/right must be matching (n_records, n_iter) arrays")
    rhos: list[float] = []
    n_undefined = 0
    for iteration in range(left.shape[1]):
        rho = spearman_rho(left[:, iteration], right[:, iteration])
        if rho is None:
            n_undefined += 1
        else:
            rhos.append(float(rho))
    observed = (
        float(np.median(np.asarray(rhos, dtype=float))) if rhos else None
    )
    return {
        "observed_median": observed,
        "n_iterations": int(left.shape[1]),
        "n_defined_iterations": int(len(rhos)),
        "n_undefined_iterations": int(n_undefined),
    }


def topic_clustered_bootstrap_projection_spearman(
    left: np.ndarray,
    right: np.ndarray,
    topics: list[str],
    *,
    seed: int,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Topic-clustered CI for the frozen paired-projection Spearman estimand.

    For each bootstrap replicate, resample complete topic clusters (keeping
    paired left/right records together) and recompute the median across
    iterations of the global tie-aware Spearman on the resampled records.
    No within-topic Spearman aggregation and no fabricated fallback replicates.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("left/right must be matching (n_records, n_iter) arrays")
    if len(topics) != left.shape[0]:
        raise ValueError("topics length must match n_records")
    topic_array = np.asarray(topics)
    unique = sorted(set(topics))
    index = {topic: np.flatnonzero(topic_array == topic) for topic in unique}
    iter_summary = per_iteration_global_spearman_summary(left, right)
    observed = iter_summary["observed_median"]
    rng = np.random.Generator(np.random.PCG64(seed))
    stats: list[float] = []
    n_invalid = 0
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[str(t)] for t in sampled])
        med = median_per_iteration_global_spearman(left[idx], right[idx])
        if med is None:
            n_invalid += 1
        else:
            stats.append(med)
    arr = np.asarray(stats, dtype=float)
    return {
        "n_bootstrap": int(arr.size),
        "n_bootstrap_requested": int(n_bootstrap),
        "n_valid_bootstrap_replicates": int(arr.size),
        "n_invalid_bootstrap_replicates": int(n_invalid),
        "n_defined_iterations": iter_summary["n_defined_iterations"],
        "n_undefined_iterations": iter_summary["n_undefined_iterations"],
        "n_iterations": iter_summary["n_iterations"],
        "n_topics": len(unique),
        "estimand": PROJECTION_BOOTSTRAP_ESTIMAND,
        "statistic": "median_of_per_iteration_global_spearman",
        "clustering": "topic",
        "observed_median": observed,
        "mean": float(arr.mean()) if arr.size else None,
        "ci95_low": float(np.quantile(arr, 0.025)) if arr.size else None,
        "ci95_high": float(np.quantile(arr, 0.975)) if arr.size else None,
        "ci95_width": (
            float(np.quantile(arr, 0.975) - np.quantile(arr, 0.025))
            if arr.size
            else None
        ),
        "seed": seed,
        "fallback_used": False,
    }


def decide_threshold_with_precision(
    *,
    observed: float | None,
    ci95_low: float | None,
    ci95_high: float | None,
    minimum: float | None = None,
    maximum_high: float | None = None,
    max_width: float | None = None,
    min_clusters: int | None = None,
    n_clusters: int | None = None,
) -> Decision:
    """Apply pass/fail/inconclusive rules with insufficient-precision gate."""
    if observed is None or ci95_low is None or ci95_high is None:
        return "inconclusive"
    width = ci95_high - ci95_low
    if max_width is not None and width > max_width:
        return "inconclusive"
    if (
        min_clusters is not None
        and n_clusters is not None
        and n_clusters < min_clusters
    ):
        return "inconclusive"
    if minimum is not None:
        if ci95_low >= minimum and observed >= minimum:
            return "pass"
        if ci95_high < minimum:
            return "fail"
        return "inconclusive"
    if maximum_high is not None:
        # Session-probe style: upper CI must be ≤ maximum_high to pass.
        if ci95_high <= maximum_high:
            return "pass"
        if ci95_low > maximum_high:
            return "fail"
        return "inconclusive"
    return "inconclusive"


def evaluate_activation_gate(
    bootstrap: dict[str, Any],
) -> dict[str, Any]:
    decision = decide_threshold_with_precision(
        observed=bootstrap.get("observed_median"),
        ci95_low=bootstrap.get("ci95_low"),
        ci95_high=bootstrap.get("ci95_high"),
        minimum=float(ACCEPTANCE_CRITERIA["paired_activation_median_cosine_min"]),
        max_width=float(ACCEPTANCE_CRITERIA["max_ci_width_for_decisive_call"]),
        min_clusters=None,
        n_clusters=bootstrap.get("n_topics"),
    )
    # Also require CI low floor when decisive.
    if decision == "pass":
        low_min = float(ACCEPTANCE_CRITERIA["paired_activation_cosine_ci95_low_min"])
        if bootstrap.get("ci95_low") is None or bootstrap["ci95_low"] < low_min:
            decision = "inconclusive"
    return {"decision": decision, "bootstrap": bootstrap}


def evaluate_session_probe_gate(
    bootstrap: dict[str, Any],
) -> dict[str, Any]:
    decision = decide_threshold_with_precision(
        observed=bootstrap.get("mean"),
        ci95_low=bootstrap.get("ci95_low"),
        ci95_high=bootstrap.get("ci95_high"),
        maximum_high=float(
            ACCEPTANCE_CRITERIA["balanced_session_probe_auroc_ci95_high_max"]
        ),
        max_width=float(ACCEPTANCE_CRITERIA["max_ci_width_for_decisive_call"]),
        min_clusters=int(ACCEPTANCE_CRITERIA["min_topic_clusters_for_session_probe"]),
        n_clusters=bootstrap.get("n_topics"),
    )
    return {"decision": decision, "bootstrap": bootstrap}


def unify_decisions(component_decisions: dict[str, Decision]) -> Decision:
    """Unified pass/fail/inconclusive across analysis components."""
    if not component_decisions:
        return "inconclusive"
    values = list(component_decisions.values())
    if any(v == "fail" for v in values):
        return "fail"
    if all(v == "pass" for v in values):
        return "pass"
    return "inconclusive"


def topic_grouped_session_probe(
    labels: np.ndarray,
    features: np.ndarray,
    topics: list[str],
    *,
    seed: int,
    n_folds: int = 5,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Topic-grouped logistic session probe; paired rows share a topic."""
    from routerinterp.representations.t011.analysis import topic_folds
    from routerinterp.representations.t011_r1.linear import (
        class_balance_weights,
        fit_logistic,
        logistic_scores,
        standardize_apply,
        standardize_fit,
    )
    from routerinterp.representations.t011_r1.nested import clustered_bootstrap_auroc

    folds = topic_folds(topics, n_folds=n_folds, seed=seed)
    oof = np.full(labels.shape[0], np.nan, dtype=float)
    for train_idx, test_idx in folds:
        mean, scale = standardize_fit(features[train_idx])
        model = fit_logistic(
            standardize_apply(features[train_idx], mean, scale),
            labels[train_idx],
            c_value=1.0,
            sample_weight=class_balance_weights(labels[train_idx]),
        )
        oof[test_idx] = logistic_scores(
            standardize_apply(features[test_idx], mean, scale), model
        )
    boot = clustered_bootstrap_auroc(
        labels, oof, topics, seed=seed + 17, n_bootstrap=n_bootstrap
    )
    boot["n_topics"] = len(set(topics))
    boot["observed_auroc"] = auroc(labels, oof)
    boot["mean"] = boot.get("mean")
    boot["n_bootstrap_requested"] = int(n_bootstrap)
    return {
        "grouping": "topic",
        "paired_records_stay_together": True,
        "oof_auroc": boot["observed_auroc"],
        "bootstrap": boot,
        "gate": evaluate_session_probe_gate(boot),
        "n_bootstrap": int(n_bootstrap),
    }
