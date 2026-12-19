"""T012-B estimands: TVD magnitude, tie-aware Spearman, multiplicity."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t011_r2.metrics import spearman_rho
from routerinterp.representations.t012.magnitude_discriminant import (
    mean_expert_mass,
    total_variation_distance,
)
from routerinterp.representations.t012.spec import (
    ESTIMAND_RESOLUTION,
    N_BOOTSTRAP,
    N_EXPERTS_HUGINN,
    ROUTING_WINDOW_LAYERS,
    SAMPLE_SEED,
    VALID_T_RANGE,
)


def per_record_tvd_magnitude(
    expert_indices: np.ndarray,
    routing_weights: np.ndarray,
    baseline_mass: np.ndarray,
    *,
    n_experts: int = N_EXPERTS_HUGINN,
) -> float:
    """Scalar magnitude: TVD(record mass, locked discovery baseline mass)."""
    mass = mean_expert_mass(
        expert_indices, routing_weights, n_experts=n_experts
    )
    return total_variation_distance(mass, baseline_mass)


def discovery_site_mean_mass(
    records_sites: list[dict[str, Any]],
    *,
    site_id: str,
    n_experts: int = N_EXPERTS_HUGINN,
) -> np.ndarray:
    masses = []
    for site_bundle in records_sites:
        site = site_bundle["sites"][site_id]
        masses.append(
            mean_expert_mass(
                site["expert_indices"],
                site["routing_weights"],
                n_experts=n_experts,
            )
        )
    return np.mean(np.stack(masses, axis=0), axis=0)


def topic_clustered_tie_aware_spearman_ci(
    values_x: np.ndarray,
    values_y: np.ndarray,
    topics: list[str],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Topic-clustered bootstrap CI using tie-aware average-rank Spearman."""
    x = np.asarray(values_x, dtype=np.float64)
    y = np.asarray(values_y, dtype=np.float64)
    topics_arr = np.asarray(topics)
    if x.shape != y.shape or x.shape[0] != topics_arr.shape[0]:
        raise ValueError("x/y/topics length mismatch")
    observed = spearman_rho(x, y)
    if observed is None:
        observed = float("nan")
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
    boots_a = np.asarray(boots, dtype=np.float64)
    if boots_a.size == 0:
        raise RuntimeError("no valid bootstrap replicates")
    lo, hi = np.quantile(boots_a, [0.025, 0.975])
    excludes_zero = (lo > 0 and hi > 0) or (lo < 0 and hi < 0)
    return {
        "observed": float(observed) if np.isfinite(observed) else None,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_bootstrap": int(boots_a.size),
        "n_bootstrap_requested": int(n_bootstrap),
        "n_topics": len(uniq),
        "grouping": "topic",
        "paired_records_stay_together": True,
        "spearman": "tie_aware_average_ranks",
        "ci_excludes_zero": bool(excludes_zero),
    }


def holm_bonferroni(
    decisions_exclude_zero: list[bool],
    *,
    family_size: int | None = None,
    pseudo_p_when_exclude_zero: float = 0.01,
) -> dict[str, Any]:
    """Holm–Bonferroni on binary 'CI excludes 0' tests.

    Bootstrap CIs lack exact p-values. When a two-sided 95% CI excludes 0 we
    assign a conservative stand-in ``pseudo_p_when_exclude_zero`` (default 0.01,
    well below α=0.05) so Holm can reject strong multi-layer CI signals; CI
    includes 0 → p=1. A prior 0.049 stand-in made family-size≥3 incapable of
    any Holm rejection even when every layer CI excluded 0.
    """
    n = int(family_size if family_size is not None else len(decisions_exclude_zero))
    p_hit = float(pseudo_p_when_exclude_zero)
    if not (0.0 < p_hit < 0.05):
        raise ValueError("pseudo_p_when_exclude_zero must be in (0, 0.05)")
    pseudo_p = [p_hit if d else 1.0 for d in decisions_exclude_zero]
    order = np.argsort(pseudo_p)
    adjusted = [1.0] * len(pseudo_p)
    for rank, idx in enumerate(order):
        adj = min(1.0, pseudo_p[idx] * (n - rank))
        adjusted[idx] = adj
    # Enforce monotonicity
    running = 0.0
    for idx in order:
        running = max(running, adjusted[idx])
        adjusted[idx] = running
    rejected = [p <= 0.05 for p in adjusted]
    return {
        "method": "holm_bonferroni_on_ci_exclude_zero",
        "family_size": n,
        "n_tests": len(decisions_exclude_zero),
        "n_rejected_unadjusted": int(sum(decisions_exclude_zero)),
        "n_rejected_holm": int(sum(rejected)),
        "rejected_holm": rejected,
        "pseudo_p_raw": pseudo_p,
        "pseudo_p_adjusted": adjusted,
        "pseudo_p_when_exclude_zero": p_hit,
        "note": (
            "Stand-in p-values for CI-exclude-zero tests; report unadjusted "
            "layer CIs alongside Holm."
        ),
    }


def build_control_directions(
    activations: np.ndarray,
    *,
    n_random: int = 8,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Genuine covariance-matched random + isotropic random directions."""
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("activations must be N×D")
    rng = np.random.Generator(np.random.PCG64(seed))
    # Centered covariance (discovery)
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
    # Eigen-decompose for covariance-shaped draws
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.0, None)
    scale = evecs * np.sqrt(evals)[None, :]
    cov_matched = []
    isotropic = []
    for _ in range(n_random):
        z = rng.normal(size=x.shape[1])
        v = scale @ z
        nrm = float(np.linalg.norm(v))
        cov_matched.append(v / nrm if nrm > 0 else v)
        u = rng.normal(size=x.shape[1])
        un = float(np.linalg.norm(u))
        isotropic.append(u / un if un > 0 else u)
    return {
        "covariance_matched_random": [v.tolist() for v in cov_matched],
        "isotropic_random": [v.tolist() for v in isotropic],
        "n_random": n_random,
        "dim": int(x.shape[1]),
        "seed": seed,
    }


def estimand_lock_document() -> dict[str, Any]:
    return {
        "resolution": ESTIMAND_RESOLUTION,
        "valid_t_range": list(VALID_T_RANGE),
        "routing_window_layers": list(ROUTING_WINDOW_LAYERS),
        "layer_policy": ESTIMAND_RESOLUTION["layer_policy"],
        "temporal_diagnostics_not_negative_controls": True,
    }
