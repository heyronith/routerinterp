"""T012-D inference: wild cluster bootstrap-t + Freedman–Lane + descriptive CI."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t012.inference import holm_bonferroni_on_pvalues
from routerinterp.representations.t012.rank_regression import (
    cluster_robust_se_focus,
    ols_focus_coefficient,
)
from routerinterp.representations.t012.spec_d import (
    ALPHA,
    N_DESCRIPTIVE_BOOTSTRAP,
    N_NULL_RESAMPLES_MIN,
    N_PRIMARY_TESTS,
)


def stream_seed(*parts: str, base: int = 0) -> int:
    """F9: derive seeds by hashing (key, stream) labels."""
    material = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return int(base + int(digest[:8], 16)) % (2**31 - 1)


def monte_carlo_p(n_ge: int, n_resamples: int) -> float:
    """(1 + #{|t*| >= |t_obs|}) / (B + 1)."""
    b = int(n_resamples)
    return float((1 + int(n_ge)) / (b + 1))


def null_restricted_wild_cluster_bootstrap_t(
    *,
    y: np.ndarray,
    x_focus: np.ndarray,
    x_nuisance: np.ndarray,
    clusters: np.ndarray,
    n_resamples: int = N_NULL_RESAMPLES_MIN,
    seed: int = 0,
    allow_test_resamples: bool = False,
) -> dict[str, Any]:
    """Null-restricted wild cluster bootstrap-t for focus coefficient.

    Assumptions (documented): exchangeability of Rademacher topic weights under
    H0; wild bootstrap-t compatible errors; independence across topic clusters.
    """
    if n_resamples < N_NULL_RESAMPLES_MIN and not allow_test_resamples:
        raise PreflightError(
            f"n_resamples={n_resamples} < minimum {N_NULL_RESAMPLES_MIN}"
        )
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    xf = np.asarray(x_focus, dtype=np.float64).reshape(-1)
    xn = np.asarray(x_nuisance, dtype=np.float64)
    if xn.ndim == 1:
        xn = xn.reshape(-1, 1)
    clusters = np.asarray(clusters)
    # Observed full model
    full = ols_focus_coefficient(
        y, xf, xn, allow_nuisance_column_drop=allow_test_resamples
    )
    se_obs = cluster_robust_se_focus(
        design=full["design"],
        residuals=full["residuals"],
        clusters=clusters,
        focus_col=1,
    )
    if se_obs["unreliable_inference"]:
        return {
            "ok": True,
            "inconclusive": True,
            "reason": "cluster_leverage_share_or_imbalance_exceeds_threshold",
            "focus": full["focus"],
            "t_obs": None,
            "bootstrap_p": None,
            "pseudo_p": False,
            "cluster_se": se_obs,
            "n_resamples": n_resamples,
            "method": "null_restricted_wild_cluster_bootstrap_t",
        }
    t_obs = full["focus"] / se_obs["se"]
    # Restricted model under H0: focus = 0
    if xn.size:
        design_r = np.column_stack([np.ones(y.shape[0]), xn])
    else:
        design_r = np.ones((y.shape[0], 1))
    beta_r, *_ = np.linalg.lstsq(design_r, y, rcond=None)
    fitted_r = design_r @ beta_r
    resid_r = y - fitted_r
    rng = np.random.Generator(np.random.PCG64(seed))
    uniq = sorted(set(clusters.tolist()))
    t_stars: list[float] = []
    for _ in range(n_resamples):
        weights = {c: float(rng.choice([-1.0, 1.0])) for c in uniq}
        w = np.asarray([weights[c] for c in clusters], dtype=np.float64)
        y_star = fitted_r + resid_r * w
        try:
            fit_s = ols_focus_coefficient(
                y_star, xf, xn, allow_nuisance_column_drop=allow_test_resamples
            )
            se_s = cluster_robust_se_focus(
                design=fit_s["design"],
                residuals=fit_s["residuals"],
                clusters=clusters,
                focus_col=1,
            )
            if se_s["se"] <= 0:
                continue
            t_stars.append(fit_s["focus"] / se_s["se"])
        except Exception:  # noqa: BLE001
            continue
    # Production requires complete valid resample counts (no silent shortfall).
    min_valid = (
        max(10, n_resamples // 10)
        if allow_test_resamples
        else int(n_resamples)  # complete
    )
    n_valid = len(t_stars)
    if n_valid < min_valid:
        return {
            "ok": True,
            "inconclusive": True,
            "reason": "incomplete_valid_bootstrap_replicates",
            "focus": full["focus"],
            "t_obs": float(t_obs),
            "bootstrap_p": None,
            "pseudo_p": False,
            "n_valid": n_valid,
            "n_resamples": n_resamples,
            "n_resamples_complete": False,
            "method": "null_restricted_wild_cluster_bootstrap_t",
        }
    t_arr = np.asarray(t_stars, dtype=np.float64)
    n_ge = int(np.sum(np.abs(t_arr) >= abs(t_obs)))
    p = monte_carlo_p(n_ge, len(t_arr))
    return {
        "ok": True,
        "inconclusive": False,
        "focus": full["focus"],
        "t_obs": float(t_obs),
        "se": se_obs["se"],
        "bootstrap_p": float(p),
        "n_ge": n_ge,
        "n_valid": n_valid,
        "n_resamples": n_resamples,
        "n_resamples_complete": n_valid >= int(n_resamples),
        "cluster_se": se_obs,
        "method": "null_restricted_wild_cluster_bootstrap_t",
        "assumptions": (
            "exchangeability_of_topic_cluster_wild_weights_under_H0",
            "error_distribution_compatibility_with_wild_bootstrap_t",
            "cluster_independence_across_topics",
        ),
        "pseudo_p": False,
    }


def freedman_lane_trajectory_permutation(
    *,
    y: np.ndarray,
    x_focus: np.ndarray,
    x_nuisance: np.ndarray,
    clusters: np.ndarray,
    record_ids: np.ndarray,
    t_index: np.ndarray,
    n_resamples: int = N_NULL_RESAMPLES_MIN,
    seed: int = 0,
    allow_test_resamples: bool = False,
) -> dict[str, Any]:
    """Freedman–Lane: permute whole-record residual trajectories within topic."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    xf = np.asarray(x_focus, dtype=np.float64).reshape(-1)
    xn = np.asarray(x_nuisance, dtype=np.float64)
    if xn.ndim == 1:
        xn = xn.reshape(-1, 1)
    clusters = np.asarray(clusters)
    record_ids = np.asarray(record_ids)
    t_index = np.asarray(t_index)
    full = ols_focus_coefficient(
        y, xf, xn, allow_nuisance_column_drop=allow_test_resamples
    )
    obs = abs(full["focus"])
    if xn.size:
        design_r = np.column_stack([np.ones(y.shape[0]), xn])
    else:
        design_r = np.ones((y.shape[0], 1))
    beta_r, *_ = np.linalg.lstsq(design_r, y, rcond=None)
    fitted_r = design_r @ beta_r
    resid_r = y - fitted_r
    rng = np.random.Generator(np.random.PCG64(seed))
    n_ge = 0
    n_valid = 0
    for _ in range(n_resamples):
        resid_star = resid_r.copy()
        for topic in sorted(set(clusters.tolist())):
            tmask = clusters == topic
            recs = sorted(set(record_ids[tmask].tolist()))
            if len(recs) < 2:
                continue
            perm = rng.permutation(recs)
            mapping = {a: b for a, b in zip(recs, perm, strict=True)}
            # Reassign residual trajectories by record, preserving t alignment
            for t in sorted(set(t_index[tmask].tolist())):
                for rec in recs:
                    src = tmask & (record_ids == rec) & (t_index == t)
                    dst_rec = mapping[rec]
                    dst = tmask & (record_ids == dst_rec) & (t_index == t)
                    if not np.any(src) or not np.any(dst):
                        continue
                    resid_star[dst] = resid_r[src]
        y_star = fitted_r + resid_star
        try:
            fit_s = ols_focus_coefficient(
                y_star, xf, xn, allow_nuisance_column_drop=allow_test_resamples
            )
            n_valid += 1
            if abs(fit_s["focus"]) >= obs:
                n_ge += 1
        except Exception:  # noqa: BLE001
            continue
    if n_valid < max(100, n_resamples // 4):
        return {
            "ok": True,
            "inconclusive": True,
            "reason": "insufficient_valid_permutation_replicates",
            "focus": full["focus"],
            "bootstrap_p": None,
            "n_valid": n_valid,
            "method": "freedman_lane_trajectory_permutation_within_topic",
        }
    p = monte_carlo_p(n_ge, n_valid)
    return {
        "ok": True,
        "inconclusive": False,
        "focus": full["focus"],
        "bootstrap_p": float(p),
        "n_ge": n_ge,
        "n_valid": n_valid,
        "n_resamples": n_resamples,
        "method": "freedman_lane_trajectory_permutation_within_topic",
        "preserves_iteration_alignment": True,
        "pseudo_p": False,
    }


def descriptive_topic_clustered_ci(
    *,
    values_x: np.ndarray,
    values_y: np.ndarray,
    topics: list[str],
    n_bootstrap: int = N_DESCRIPTIVE_BOOTSTRAP,
    seed: int = 0,
) -> dict[str, Any]:
    """Descriptive percentile CI (not for Holm). Uses Spearman for reporting."""
    from routerinterp.representations.t011_r2.metrics import spearman_rho

    x = np.asarray(values_x, dtype=np.float64)
    y = np.asarray(values_y, dtype=np.float64)
    topics_arr = np.asarray(topics)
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
        raise PreflightError("no descriptive bootstrap replicates")
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "observed_spearman": (
            float(observed) if observed is not None and np.isfinite(observed) else None
        ),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_bootstrap": len(boots),
        "role": "descriptive_only_not_for_holm",
        "method": "topic_clustered_percentile_bootstrap",
    }


def leave_one_topic_out_focus(
    *,
    y: np.ndarray,
    x_focus: np.ndarray,
    x_nuisance: np.ndarray,
    clusters: np.ndarray,
) -> dict[str, Any]:
    """Refit focus coef dropping each topic; report range."""
    clusters = np.asarray(clusters)
    uniq = sorted(set(clusters.tolist()))
    coefs: dict[str, float] = {}
    for topic in uniq:
        keep = clusters != topic
        if int(np.sum(keep)) < 10:
            continue
        xn = np.asarray(x_nuisance)
        fit = ols_focus_coefficient(
            np.asarray(y)[keep],
            np.asarray(x_focus)[keep],
            xn[keep] if xn.size else None,
        )
        coefs[str(topic)] = float(fit["focus"])
    vals = list(coefs.values())
    return {
        "n_topics_dropped": len(coefs),
        "focus_by_omitted_topic": coefs,
        "focus_min": float(min(vals)) if vals else None,
        "focus_max": float(max(vals)) if vals else None,
        "sign_consistent": (
            bool(all(v > 0 for v in vals) or all(v < 0 for v in vals))
            if vals
            else False
        ),
    }


def primary_multiplicity(
    p_values: list[float | None],
    *,
    inconclusive_flags: list[bool] | None = None,
) -> dict[str, Any]:
    """Holm on primary p-values; inconclusive tests never count as significant."""
    flags = inconclusive_flags or [False] * len(p_values)
    safe_p: list[float | None] = []
    for p, inc in zip(p_values, flags, strict=True):
        if inc or p is None:
            safe_p.append(1.0)  # cannot reject
        else:
            safe_p.append(p)
    multi = holm_bonferroni_on_pvalues(
        safe_p, alpha=ALPHA, family_size=N_PRIMARY_TESTS
    )
    multi["inconclusive_flags"] = list(flags)
    multi["calibration_failure_policy"] = "inconclusive_not_significant"
    multi["n_inconclusive"] = int(sum(flags))
    return multi
