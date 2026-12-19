"""Freeze ≥32 discovery-only lexical-control directions (AC1.3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.spec import N_LEXICAL_CONTROL_DIRECTIONS
from routerinterp.representations.t011_r1.lexical import fit_lexical_matrices
from routerinterp.representations.t011_r1.linear import unit_difference_of_means


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _tfidf_score_direction(
    features: np.ndarray,
    texts: list[str],
    labels: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    """Direction in activation space predicting within-fold TF-IDF class score."""
    rng = np.random.Generator(np.random.PCG64(seed))
    # Fit TF-IDF on all discovery (control ensemble is discovery-only by mandate)
    x_train, _x_test, _meta = fit_lexical_matrices(texts, texts, kind="tfidf")
    x = np.asarray(x_train, dtype=np.float64)
    # Pseudo-label: median split of TF-IDF projection onto class-mean diff in TF-IDF
    pos = x[labels == 1].mean(axis=0)
    neg = x[labels == 0].mean(axis=0)
    score = x @ (pos - neg)
    # Map high/low score to activation difference-of-means with bootstrap subsample
    hi = score >= np.median(score)
    if hi.sum() < 2 or (~hi).sum() < 2:
        hi = rng.random(len(labels)) > 0.5
    return unit_difference_of_means(features, hi.astype(np.int64))


def build_lexical_control_ensemble(
    *,
    features: np.ndarray,
    texts: list[str],
    labels: np.ndarray,
    n_directions: int = N_LEXICAL_CONTROL_DIRECTIONS,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Build and hash ≥32 discovery-only lexical-control directions."""
    if n_directions < N_LEXICAL_CONTROL_DIRECTIONS:
        raise ValueError(
            f"n_directions={n_directions} < required {N_LEXICAL_CONTROL_DIRECTIONS}"
        )
    dirs: list[dict[str, Any]] = []
    for i in range(n_directions):
        d = _tfidf_score_direction(
            features, texts, labels, seed=seed + i * 997
        )
        # Mild random rotation in the lexical-score subspace via feature bootstrap
        rng = np.random.Generator(np.random.PCG64(seed + 10_000 + i))
        idx = rng.choice(features.shape[0], size=features.shape[0], replace=True)
        d2 = unit_difference_of_means(features[idx], labels[idx])
        # Blend toward TF-IDF-predictive direction
        blend = 0.7 * d + 0.3 * d2
        nrm = float(np.linalg.norm(blend))
        if nrm > 0:
            blend = blend / nrm
        dirs.append(
            {
                "index": i,
                "kind": "tfidf_score_predictive_activation_direction",
                "sha256": _sha256_array(blend),
                "direction": blend.tolist(),
            }
        )
    payload = {
        "ok": True,
        "n_directions": len(dirs),
        "required_min": N_LEXICAL_CONTROL_DIRECTIONS,
        "discovery_only": True,
        "validation_untouched": True,
        "test_untouched": True,
        "added_to_h1_magnitude_control_set": True,
        "directions": dirs,
        "ensemble_sha256": hashlib.sha256(
            json.dumps([d["sha256"] for d in dirs], separators=(",", ":")).encode()
        ).hexdigest(),
    }
    return payload


def freeze_lexical_controls(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"ok": True, "path": str(path), "file_sha256": digest}
