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
    PROBE_STEERING_MEAN_COSINE,
    T011_PROBES_PATH,
    T011_PROBES_SHA256,
)
from routerinterp.representations.ipr03_r5.canonical_directions import sha256_file
from routerinterp.representations.t011.linear import logistic_scores, standardize_apply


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


def mean_probe_steering_cosine(root: Path | None = None) -> float:
    direction = load_target_direction(root)
    folds = load_desperation_probe_folds(root, iteration=0)
    weights = [np.asarray(fold["coef"], dtype=np.float64) for fold in folds]
    mean_weight = np.mean(np.stack(weights, axis=0), axis=0)
    cosine = float(
        np.dot(mean_weight, direction)
        / (float(np.linalg.norm(mean_weight)) * float(np.linalg.norm(direction)))
    )
    if abs(cosine - PROBE_STEERING_MEAN_COSINE) > 1e-9:
        raise PreflightError("probe-steering cosine differs from the locked value")
    if abs(cosine) >= 0.95:
        raise PreflightError(
            "independent readout is not distinct from the intervention"
        )
    return cosine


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
    }
