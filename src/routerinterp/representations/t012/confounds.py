"""Prespecified confounding adjustments for T012-C corrected analysis."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t011.lexical import fit_vocabulary, transform_tfidf
from routerinterp.representations.t011.linear import ols_residualize
from routerinterp.representations.t012.spec_c import (
    CONTROL_DIRECTION_SEED,
    N_SEMANTIC_ENSEMBLE,
    SAMPLE_SEED,
    TFIDF_N_PCS,
)


def residualize_vector(y: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """OLS residualize y on covariates (discovery-only; no test leakage)."""
    fit = ols_residualize(
        np.asarray(y, dtype=float),
        np.asarray(covariates, dtype=float),
    )
    return np.asarray(fit["residuals"], dtype=np.float64)


def tfidf_pc_covariates(
    texts: list[str],
    *,
    n_pcs: int = TFIDF_N_PCS,
) -> dict[str, Any]:
    """Discovery TF-IDF → top principal components as lexical confound covariates."""
    vocab = fit_vocabulary(texts)
    matrix, idf = transform_tfidf(texts, vocab)
    # PCA via SVD
    xc = matrix - matrix.mean(axis=0, keepdims=True)
    _u, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = int(min(n_pcs, vt.shape[0], matrix.shape[0] - 1))
    if k <= 0:
        raise ValueError("insufficient rank for TF-IDF PCs")
    pcs = xc @ vt[:k].T
    return {
        "pcs": pcs.astype(np.float64),
        "n_pcs": k,
        "vocab_size": len(vocab),
        "idf_norm": float(np.linalg.norm(idf)),
        "explained_singular_values": [float(v) for v in s[:k]],
    }


def semantic_non_affect_directions(
    activations: np.ndarray,
    *,
    n_directions: int = N_SEMANTIC_ENSEMBLE,
    seed: int = CONTROL_DIRECTION_SEED,
) -> dict[str, Any]:
    """Discovery PCA directions as non-affect semantic ensemble controls.

    Uses leading principal axes of centered activations (topic/style bulk
    variance), unit-normalized. Affect directions are not used here.
    """
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("activations must be N×D")
    xc = x - x.mean(axis=0, keepdims=True)
    # Covariance eigendecomposition; take top directions
    cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    dirs: list[np.ndarray] = []
    for i in range(min(n_directions, evecs.shape[1])):
        v = evecs[:, order[i]]
        nrm = float(np.linalg.norm(v))
        dirs.append(v / nrm if nrm > 0 else v)
    # Also mix with a few isotropic complements for ensemble breadth
    rng = np.random.Generator(np.random.PCG64(seed + 17))
    while len(dirs) < n_directions:
        u = rng.normal(size=x.shape[1])
        # Orthogonalize against existing PCA dirs (modified Gram-Schmidt lite)
        for d in dirs:
            u = u - float(np.dot(u, d)) * d
        nrm = float(np.linalg.norm(u))
        if nrm > 1e-12:
            dirs.append(u / nrm)
        else:
            break
    return {
        "directions": [d.tolist() for d in dirs[:n_directions]],
        "n_directions": len(dirs[:n_directions]),
        "construction": "discovery_pca_leading_axes_plus_orthogonal_fill",
        "seed": seed,
    }


def previous_routing_covariate(y_prev: np.ndarray) -> np.ndarray:
    """Shape previous-routing TVD scalar as N×1 covariate."""
    return np.asarray(y_prev, dtype=np.float64).reshape(-1, 1)


def recurrence_depth_sign_consistency(
    per_t_observed: dict[int, float],
) -> dict[str, Any]:
    """Sign consistency of associations across source iterations t."""
    signs = []
    for _t, rho in sorted(per_t_observed.items()):
        if rho is None or not np.isfinite(rho) or rho == 0.0:
            continue
        signs.append(1 if rho > 0 else -1)
    if not signs:
        return {
            "ok": False,
            "n_valid_t": 0,
            "majority_sign": None,
            "fraction_agreeing": None,
            "majority_consistency": False,
        }
    majority = 1 if sum(signs) >= 0 else -1
    agree = sum(1 for s in signs if s == majority) / len(signs)
    return {
        "ok": True,
        "n_valid_t": len(signs),
        "majority_sign": majority,
        "fraction_agreeing": float(agree),
        "majority_consistency": bool(agree > 0.5),
        "per_t_observed": {str(k): v for k, v in per_t_observed.items()},
        "seed_note": SAMPLE_SEED,
    }


def ensemble_association_summary(
    associations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize an ensemble of association dicts (observed / CI / p)."""
    obs = [a["observed"] for a in associations if a.get("observed") is not None]
    excl = [bool(a.get("ci_excludes_zero")) for a in associations]
    ps = [
        a.get("bootstrap_p")
        for a in associations
        if a.get("bootstrap_p") is not None
    ]
    return {
        "n_ensemble": len(associations),
        "n_ci_excludes_zero": int(sum(excl)),
        "fraction_ci_excludes_zero": float(sum(excl) / max(1, len(excl))),
        "observed_median": float(np.median(obs)) if obs else None,
        "observed_mean": float(np.mean(obs)) if obs else None,
        "observed_abs_median": float(np.median(np.abs(obs))) if obs else None,
        "bootstrap_p_median": float(np.median(ps)) if ps else None,
        "members": associations,
    }
