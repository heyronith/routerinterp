"""Independent T011 logistic readout, distinct from the intervention direction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.dose import load_target_direction
from routerinterp.representations.ipr03_a.spec import (
    H2_H3_READOUT_ITERATION,
    HISTORICAL_RAW_COEF_PROBE_STEERING_COSINE,
    PROBE_STEERING_ACTIVATION_COSINE_ITER0,
    PROBE_STEERING_ACTIVATION_COSINE_ITER2,
    T011_PROBES_PATH,
    T011_PROBES_SHA256,
)
from routerinterp.representations.ipr03_r5.canonical_directions import sha256_file
from routerinterp.representations.t011.linear import (
    STANDARDIZE_EPS,
    logistic_scores,
    standardize_apply,
)

LOCKED_ACTIVATION_COSINES = {
    0: PROBE_STEERING_ACTIVATION_COSINE_ITER0,
    2: PROBE_STEERING_ACTIVATION_COSINE_ITER2,
}


def load_desperation_probe_folds(
    root: Path | None = None,
    *,
    iteration: int = 0,
) -> list[dict[str, Any]]:
    base = Path(root or repo_root())
    path = base / T011_PROBES_PATH
    if sha256_file(path) != T011_PROBES_SHA256:
        raise PreflightError("T011 probes hash differs from the pin")
    payload = json.loads(path.read_text(encoding="utf-8"))
    key = f"primary/desperation/iterations/{iteration}/probe/fold_models"
    folds = payload.get(key)
    if not isinstance(folds, list) or len(folds) != 5:
        raise PreflightError(
            f"missing independent probe folds for iteration {iteration}"
        )
    return folds


def activation_space_direction(fold: dict[str, Any]) -> np.ndarray:
    """Map standardized logistic coefficients into activation space."""
    coef = np.asarray(fold["coef"], dtype=np.float64).reshape(-1)
    scale = np.asarray(fold["standardize_scale"], dtype=np.float64).reshape(-1)
    if coef.shape != scale.shape:
        raise PreflightError("probe coefficient and scale dimensions differ")
    scale = np.where(scale < STANDARDIZE_EPS, 1.0, scale)
    return coef / scale


def _mean_cosine(weights: list[np.ndarray], direction: np.ndarray) -> float:
    mean_weight = np.mean(np.stack(weights, axis=0), axis=0)
    cosine = float(
        np.dot(mean_weight, direction)
        / (float(np.linalg.norm(mean_weight)) * float(np.linalg.norm(direction)))
    )
    return cosine


def historical_raw_coef_cosine(root: Path | None = None) -> float:
    """Historical standardized-coefficient cosine, retained as a superseded lock."""
    direction = load_target_direction(root)
    folds = load_desperation_probe_folds(root, iteration=0)
    weights = [np.asarray(fold["coef"], dtype=np.float64) for fold in folds]
    cosine = _mean_cosine(weights, direction)
    if abs(cosine - HISTORICAL_RAW_COEF_PROBE_STEERING_COSINE) > 1e-9:
        raise PreflightError(
            "historical raw-coefficient cosine differs from the archived value"
        )
    return cosine


def mean_probe_steering_cosine(
    root: Path | None = None,
    *,
    iteration: int = H2_H3_READOUT_ITERATION,
) -> float:
    """Activation-space distinctness cosine at the requested readout iteration."""
    direction = load_target_direction(root)
    folds = load_desperation_probe_folds(root, iteration=iteration)
    weights = [activation_space_direction(fold) for fold in folds]
    cosine = _mean_cosine(weights, direction)
    locked = LOCKED_ACTIVATION_COSINES.get(int(iteration))
    if locked is not None and abs(cosine - locked) > 1e-9:
        raise PreflightError(
            "activation-space probe-steering cosine differs from the locked value"
        )
    if abs(cosine) >= 0.95:
        raise PreflightError(
            "independent readout is not distinct from the intervention"
        )
    return cosine


def readout_distinctness_report(root: Path | None = None) -> dict[str, Any]:
    historical_raw_coef_cosine(root)
    iter0 = mean_probe_steering_cosine(root, iteration=0)
    iter2 = mean_probe_steering_cosine(root, iteration=H2_H3_READOUT_ITERATION)
    extra = {}
    for iteration in range(0, 8):
        extra[str(iteration)] = mean_probe_steering_cosine(root, iteration=iteration)
    return {
        "coordinate_system": "activation_space",
        "map": "coef / standardize_scale",
        "historical_raw_coef_cosine_iter0": HISTORICAL_RAW_COEF_PROBE_STEERING_COSINE,
        "historical_raw_coef_superseded": True,
        "activation_space_cosine_iter0": iter0,
        "activation_space_cosine_iter2": iter2,
        "primary_readout_iteration": H2_H3_READOUT_ITERATION,
        "per_iteration_activation_space_cosine": extra,
        "distinct_from_intervention_direction": True,
        "scoring_remains_standardized_logistic": True,
    }


def score_independent_readout(
    state: np.ndarray,
    *,
    iteration: int,
    root: Path | None = None,
) -> dict[str, Any]:
    """Average the five discovery fold logistic scores after stored standardization."""
    folds = load_desperation_probe_folds(root, iteration=iteration)
    vector = np.asarray(state, dtype=np.float64).reshape(1, -1)
    scores = []
    for fold in folds:
        standardized = standardize_apply(
            vector,
            np.asarray(fold["standardize_mean"], dtype=np.float64),
            np.asarray(fold["standardize_scale"], dtype=np.float64),
        )
        scores.append(float(logistic_scores(standardized, fold)[0]))
    return {
        "iteration": iteration,
        "n_folds": len(scores),
        "mean_score": float(np.mean(scores)),
        "fold_scores": scores,
        "orientation": "positive_toward_desperation",
        "method": "t011_l2_logistic_regression",
        "distinct_from_intervention_direction": True,
        "coordinate_system": "activation_space_distinctness",
    }
