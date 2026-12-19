"""T012-C genuine topic-clustered bootstrap inference (no pseudo-p)."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t011_r2.metrics import spearman_rho
from routerinterp.representations.t012.spec_c import ALPHA, N_BOOTSTRAP, SAMPLE_SEED


def topic_clustered_bootstrap_replicates(
    values_x: np.ndarray,
    values_y: np.ndarray,
    topics: list[str],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SAMPLE_SEED,
) -> tuple[float | None, np.ndarray]:
    """Return (observed Spearman, topic-clustered bootstrap ρ*)."""
    x = np.asarray(values_x, dtype=np.float64)
    y = np.asarray(values_y, dtype=np.float64)
    topics_arr = np.asarray(topics)
    if x.shape != y.shape or x.shape[0] != topics_arr.shape[0]:
        raise ValueError("x/y/topics length mismatch")
    observed = spearman_rho(x, y)
    uniq = sorted(set(topics_arr.tolist()))
    rng = np.random.Generator(np.random.PCG64(seed))
    boots: list[float] = []
    for _ in range(n_bootstrap):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        xs: list[float] = []
        ys: list[float] = []
        for topic in chosen:
            mask = topics_arr == topic
            xs.extend(x[mask].tolist())
            ys.extend(y[mask].tolist())
        rho = spearman_rho(np.asarray(xs), np.asarray(ys))
        if rho is not None and np.isfinite(rho):
            boots.append(float(rho))
    if not boots:
        raise RuntimeError("no valid bootstrap replicates")
    return (
        float(observed) if observed is not None and np.isfinite(observed) else None,
        np.asarray(boots, dtype=np.float64),
    )


def percentile_bootstrap_p(boots: np.ndarray) -> float:
    """Two-sided percentile p for H0: ρ=0 from bootstrap replicates.

    p = 2 * min(#{ρ* ≤ 0}, #{ρ* ≥ 0}) / B, floored at 1/(B+1).
    """
    boots_a = np.asarray(boots, dtype=np.float64)
    boots_a = boots_a[np.isfinite(boots_a)]
    b = int(boots_a.size)
    if b == 0:
        return 1.0
    n_le = int(np.sum(boots_a <= 0.0))
    n_ge = int(np.sum(boots_a >= 0.0))
    raw = 2.0 * min(n_le, n_ge) / float(b)
    floor = 1.0 / float(b + 1)
    return float(min(1.0, max(floor, raw)))


def topic_clustered_tie_aware_inference(
    values_x: np.ndarray,
    values_y: np.ndarray,
    topics: list[str],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Point estimate, percentile CI, and genuine bootstrap p (no pseudo-p)."""
    observed, boots = topic_clustered_bootstrap_replicates(
        values_x, values_y, topics, n_bootstrap=n_bootstrap, seed=seed
    )
    lo, hi = np.quantile(boots, [0.025, 0.975])
    excludes_zero = (lo > 0 and hi > 0) or (lo < 0 and hi < 0)
    p_boot = percentile_bootstrap_p(boots)
    return {
        "observed": observed,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ci_excludes_zero": bool(excludes_zero),
        "bootstrap_p": float(p_boot),
        "n_bootstrap": int(boots.size),
        "n_bootstrap_requested": int(n_bootstrap),
        "n_topics": len(set(topics)),
        "grouping": "topic",
        "paired_records_stay_together": True,
        "spearman": "tie_aware_average_ranks",
        "p_value_method": "two_sided_percentile_bootstrap_under_H0_rho_eq_0",
        "pseudo_p": False,
    }


def holm_bonferroni_on_pvalues(
    p_values: list[float | None],
    *,
    alpha: float = ALPHA,
    family_size: int | None = None,
) -> dict[str, Any]:
    """Classic Holm–Bonferroni on genuine p-values (no CI pseudo-p)."""
    n = int(family_size if family_size is not None else len(p_values))
    raw = [
        1.0
        if p is None or not np.isfinite(p)
        else float(min(1.0, max(0.0, p)))
        for p in p_values
    ]
    order = list(np.argsort(raw))
    adjusted = [1.0] * len(raw)
    for rank, idx in enumerate(order):
        adjusted[idx] = min(1.0, raw[idx] * (n - rank))
    # Enforce monotonicity in the sorted order
    running = 0.0
    for idx in order:
        running = max(running, adjusted[idx])
        adjusted[idx] = running
    rejected = [p <= alpha for p in adjusted]
    return {
        "method": "holm_bonferroni_on_bootstrap_p_values",
        "alpha": float(alpha),
        "family_size": n,
        "n_tests": len(raw),
        "p_raw": raw,
        "p_adjusted": adjusted,
        "rejected_holm": rejected,
        "n_rejected_unadjusted": int(sum(p <= alpha for p in raw)),
        "n_rejected_holm": int(sum(rejected)),
        "pseudo_p": False,
    }


def retire_pseudo_p_document() -> dict[str, Any]:
    return {
        "retired_functions": (
            "routerinterp.representations.t012.estimands.holm_bonferroni",
        ),
        "retired_methods": (
            "holm_bonferroni_on_ci_exclude_zero",
            "T012-B-MULT-01_pseudo_p_0_01",
        ),
        "replacement": "holm_bonferroni_on_bootstrap_p_values",
        "status": "retired_do_not_use_for_scientific_claims",
    }
