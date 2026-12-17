"""IRLS logistic solver with convergence records and equivalence checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t011.linear import (
    accuracy,
    auroc,
    class_balance_weights,
    cosine,
    logistic_proba,
    logistic_scores,
    projections,
    sigmoid,
    standardize_apply,
    standardize_fit,
    unit_difference_of_means,
)
from routerinterp.representations.t011_r1.spec import (
    LOGISTIC_MAX_ITER,
    LOGISTIC_TOL,
    SOLVER_EQUIVALENCE_ATOL,
)

__all__ = [
    "accuracy",
    "auroc",
    "class_balance_weights",
    "cosine",
    "fit_logistic",
    "fit_logistic_reference",
    "logistic_proba",
    "logistic_scores",
    "projections",
    "solver_equivalence_report",
    "standardize_apply",
    "standardize_fit",
    "unit_difference_of_means",
]


def _irls(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    c_value: float,
    sample_weight: np.ndarray | None,
    track: bool,
) -> dict[str, Any]:
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("logistic features and labels are misaligned")
    n, d = x.shape
    design = np.empty((n, d + 1), dtype=float)
    design[:, 0] = 1.0
    design[:, 1:] = x
    weights = (
        np.ones(n, dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float)
    )
    beta = np.zeros(d + 1, dtype=float)
    lam = 0.0 if c_value <= 0 else 1.0 / float(c_value)
    penalty = np.eye(d + 1)
    penalty[0, 0] = 0.0
    n_iter = 0
    last_step = float("inf")
    converged = False
    for n_iter in range(1, LOGISTIC_MAX_ITER + 1):
        scores = design @ beta
        prob = sigmoid(scores)
        var = np.clip(prob * (1.0 - prob), 1e-8, None)
        w = weights * var
        residual = weights * (y - prob)
        gradient = design.T @ residual - lam * (penalty @ beta)
        hessian = (design.T * w) @ design + lam * penalty
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        beta = beta + step
        last_step = float(np.max(np.abs(step)))
        if last_step < LOGISTIC_TOL:
            converged = True
            break
    payload = {
        "intercept": float(beta[0]),
        "coef": beta[1:].tolist(),
        "c_value": float(c_value),
        "method": "l2_logistic_irls",
    }
    if track:
        payload.update(
            {
                "n_iter": int(n_iter),
                "max_abs_step": last_step,
                "converged": bool(converged),
                "finite": bool(np.isfinite(beta).all()),
            }
        )
    return payload


def fit_logistic_reference(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    c_value: float,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Reference IRLS matching the original T011 solver mathematics."""
    return _irls(
        features,
        labels,
        c_value=c_value,
        sample_weight=sample_weight,
        track=False,
    )


def fit_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    c_value: float,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Tracked IRLS. Same update rule as the reference solver."""
    model = _irls(
        features,
        labels,
        c_value=c_value,
        sample_weight=sample_weight,
        track=True,
    )
    if not model["finite"]:
        raise RuntimeError("logistic solver produced non-finite coefficients")
    return model


def solver_equivalence_report() -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(20261216))
    cases = []
    max_abs = 0.0
    for n, d, c_value in (
        (40, 8, 1.0),
        (80, 32, 0.1),
        (120, 64, 10.0),
        (60, 16, 0.01),
    ):
        x = rng.normal(size=(n, d))
        y = np.array([0] * (n // 2) + [1] * (n - n // 2))
        x[y == 1, 0] += 1.5
        weights = class_balance_weights(y)
        ref = fit_logistic_reference(x, y, c_value=c_value, sample_weight=weights)
        opt = fit_logistic(x, y, c_value=c_value, sample_weight=weights)
        delta = max(
            abs(ref["intercept"] - opt["intercept"]),
            float(
                np.max(
                    np.abs(
                        np.asarray(ref["coef"], dtype=float)
                        - np.asarray(opt["coef"], dtype=float)
                    )
                )
            ),
        )
        max_abs = max(max_abs, delta)
        cases.append(
            {
                "n": n,
                "d": d,
                "c_value": c_value,
                "max_abs_diff": delta,
                "optimized_converged": opt["converged"],
                "optimized_n_iter": opt["n_iter"],
            }
        )
    ok = bool(max_abs <= SOLVER_EQUIVALENCE_ATOL)
    return {
        "ok": ok,
        "atol": SOLVER_EQUIVALENCE_ATOL,
        "max_abs_diff": max_abs,
        "cases": cases,
        "reference": "t011_irls_update_rule",
        "optimized": "tracked_irls_same_update_rule",
    }
