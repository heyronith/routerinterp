"""Numpy linear models and ranking metrics for T011."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t011.spec import (
    LOGISTIC_MAX_ITER,
    LOGISTIC_TOL,
    STANDARDIZE_EPS,
)


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def standardize_fit(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale < STANDARDIZE_EPS, 1.0, scale)
    return mean, scale


def standardize_apply(
    matrix: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    return (matrix - mean) / scale


def class_balance_weights(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    n = float(labels.shape[0])
    weights = np.ones(labels.shape[0], dtype=float)
    for value in (0, 1):
        mask = labels == value
        count = float(mask.sum())
        if count > 0:
            weights[mask] = n / (2.0 * count)
    return weights


def fit_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    c_value: float,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """L2 logistic regression with unpenalized intercept, via IRLS."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("logistic features and labels are misaligned")
    n, d = x.shape
    design = np.column_stack([np.ones(n), x])
    weights = (
        np.ones(n, dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float)
    )
    beta = np.zeros(d + 1, dtype=float)
    lam = 0.0 if c_value <= 0 else 1.0 / float(c_value)
    penalty = np.eye(d + 1)
    penalty[0, 0] = 0.0
    for _ in range(LOGISTIC_MAX_ITER):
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
        if float(np.max(np.abs(step))) < LOGISTIC_TOL:
            break
    return {
        "intercept": float(beta[0]),
        "coef": beta[1:].tolist(),
        "c_value": float(c_value),
        "method": "l2_logistic_irls",
    }


def logistic_scores(features: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    coef = np.asarray(model["coef"], dtype=float)
    return float(model["intercept"]) + np.asarray(features, dtype=float) @ coef


def logistic_proba(features: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    return sigmoid(logistic_scores(features, model))


def auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.shape[0], dtype=float)
    i = 0
    while i < s.shape[0]:
        j = i
        while j + 1 < s.shape[0] and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    rank_pos = ranks[y == 1].sum()
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    return float((rank_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def accuracy(labels: np.ndarray, proba: np.ndarray, *, threshold: float = 0.5) -> float:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return float(np.mean(pred == np.asarray(labels, dtype=int)))


def unit_difference_of_means(
    features: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    pos = features[labels == 1]
    neg = features[labels == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("difference-of-means requires both classes")
    direction = pos.mean(axis=0) - neg.mean(axis=0)
    norm = float(np.linalg.norm(direction))
    if norm < STANDARDIZE_EPS:
        return np.zeros_like(direction)
    return direction / norm


def projections(features: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return np.asarray(features, dtype=float) @ np.asarray(direction, dtype=float)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < STANDARDIZE_EPS or nb < STANDARDIZE_EPS:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def ols_residualize(
    targets: np.ndarray, covariates: np.ndarray
) -> dict[str, Any]:
    y = np.asarray(targets, dtype=float)
    x = np.asarray(covariates, dtype=float)
    if y.ndim != 1 or x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("residualization arrays are misaligned")
    design = np.column_stack([np.ones(y.shape[0]), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ beta
    return {
        "intercept": float(beta[0]),
        "coefficients": [float(v) for v in beta[1:]],
        "residuals": y - fitted,
        "fitted": fitted,
    }


def apply_ols(
    targets: np.ndarray, covariates: np.ndarray, fit: dict[str, Any]
) -> np.ndarray:
    x = np.asarray(covariates, dtype=float)
    beta = np.asarray(fit["coefficients"], dtype=float)
    fitted = float(fit["intercept"]) + x @ beta
    return np.asarray(targets, dtype=float) - fitted
