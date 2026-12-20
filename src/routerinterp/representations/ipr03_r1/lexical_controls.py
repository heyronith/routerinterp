"""Discovery-only lexical-control ensembles (AC1.3) — construct/iteration scoped."""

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


def _within_category_lexical_score(
    texts: list[str],
    labels: np.ndarray,
    *,
    category_mask: np.ndarray,
) -> np.ndarray:
    """Cross-fitted TF-IDF score within one category (lexical density)."""
    idx = np.where(category_mask)[0]
    if len(idx) < 8:
        raise ValueError("insufficient within-category samples for lexical target")
    sub_texts = [texts[i] for i in idx]
    x, _, _ = fit_lexical_matrices(sub_texts, sub_texts, kind="tfidf")
    x = np.asarray(x, dtype=np.float64)
    # Density proxy: row L1 norm of TF-IDF
    score = x.sum(axis=1)
    if float(np.std(score)) < 1e-12:
        raise ValueError("degenerate lexical target: tied/constant TF-IDF scores")
    # Median split must yield both classes
    hi = score >= np.median(score)
    if int(hi.sum()) < 2 or int((~hi).sum()) < 2:
        raise ValueError("degenerate lexical target: median split collapses")
    full = np.full(len(texts), np.nan)
    full[idx] = score
    return full


def build_lexical_control_ensemble(
    *,
    features: np.ndarray,
    texts: list[str],
    labels: np.ndarray,
    n_directions: int = N_LEXICAL_CONTROL_DIRECTIONS,
    seed: int = 20261221,
    category_mask: np.ndarray | None = None,
    construct: str | None = None,
    iteration: int | None = None,
) -> dict[str, Any]:
    """≥32 distinct within-category lexical-predictive directions.

    Does not blend class-mean (affect) directions into controls.
    Rejects degenerate/tied lexical targets instead of random fallback.
    """
    if n_directions < N_LEXICAL_CONTROL_DIRECTIONS:
        raise ValueError(
            f"n_directions={n_directions} < required {N_LEXICAL_CONTROL_DIRECTIONS}"
        )
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    if category_mask is None:
        # Default: positive class within-category when labels are binary
        category_mask = labels == 1
    category_mask = np.asarray(category_mask, dtype=bool)
    scores = _within_category_lexical_score(texts, labels, category_mask=category_mask)
    valid = np.isfinite(scores)
    if int(valid.sum()) < 8:
        raise ValueError("insufficient finite lexical scores")

    rng = np.random.Generator(np.random.PCG64(seed))
    dirs: list[dict[str, Any]] = []
    # Build diverse controls via bootstrap of feature rows *within category*,
    # predicting high vs low lexical score (not class label).
    cat_idx = np.where(category_mask & valid)[0]
    score_sub = scores[cat_idx]
    med = float(np.median(score_sub))
    y_lex = (score_sub >= med).astype(np.int64)
    if y_lex.sum() < 2 or (1 - y_lex).sum() < 2:
        raise ValueError("degenerate lexical target after within-category split")

    class_dir = unit_difference_of_means(features[cat_idx], labels[cat_idx]) if (
        labels[cat_idx].sum() >= 2 and (labels[cat_idx] == 0).sum() >= 2
    ) else np.zeros(features.shape[1])

    attempts = 0
    while len(dirs) < n_directions and attempts < n_directions * 20:
        attempts += 1
        boot = rng.choice(len(cat_idx), size=len(cat_idx), replace=True)
        # Feature subsample columns for diversity
        cols = rng.choice(
            features.shape[1],
            size=max(2, features.shape[1] // 2),
            replace=False,
        )
        feat_b = features[cat_idx][boot][:, cols]
        y_b = y_lex[boot]
        if y_b.sum() < 2 or (1 - y_b).sum() < 2:
            continue
        # Direction in selected coords, then embed into full space
        d_sub = unit_difference_of_means(feat_b, y_b)
        d = np.zeros(features.shape[1], dtype=np.float64)
        d[cols] = d_sub
        nrm = float(np.linalg.norm(d))
        if nrm < 1e-12:
            continue
        d = d / nrm
        # Reject near-copies of class direction
        if float(np.linalg.norm(class_dir)) > 0:
            if abs(float(np.dot(d, class_dir))) >= 0.5:
                continue
        # Reject near-duplicates of existing controls
        if any(abs(float(np.dot(d, np.asarray(x["direction"])))) >= 0.5 for x in dirs):
            continue
        dirs.append(
            {
                "index": len(dirs),
                "kind": "within_category_tfidf_density_predictive",
                "construct": construct,
                "iteration": iteration,
                "sha256": _sha256_array(d),
                "direction": d.tolist(),
                "lexical_predictability_proxy": (
                    float(np.corrcoef(score_sub, features[cat_idx] @ d)[0, 1])
                    if np.std(features[cat_idx] @ d) > 0
                    else 0.0
                ),
            }
        )

    if len(dirs) < N_LEXICAL_CONTROL_DIRECTIONS:
        raise ValueError(
            f"insufficient valid lexical controls: got {len(dirs)} "
            f"< {N_LEXICAL_CONTROL_DIRECTIONS} (criterion unmet)"
        )

    mat = np.asarray([x["direction"] for x in dirs], dtype=np.float64)
    gram = mat @ mat.T
    off = np.abs(gram[~np.eye(len(dirs), dtype=bool)])
    payload = {
        "ok": True,
        "n_directions": len(dirs),
        "required_min": N_LEXICAL_CONTROL_DIRECTIONS,
        "discovery_only": True,
        "construct": construct,
        "iteration": iteration,
        "within_category": True,
        "no_class_mean_blend": True,
        "median_pairwise_abs_cosine": float(np.median(off)),
        "median_abs_cosine_vs_class": float(
            np.median(np.abs(mat @ class_dir))
            if float(np.linalg.norm(class_dir)) > 0
            else 0.0
        ),
        "effective_rank_proxy": float(np.linalg.matrix_rank(mat, tol=1e-6)),
        "directions": dirs,
        "ensemble_sha256": hashlib.sha256(
            json.dumps([d["sha256"] for d in dirs], separators=(",", ":")).encode()
        ).hexdigest(),
    }
    if payload["median_pairwise_abs_cosine"] >= 0.5:
        raise ValueError("lexical controls insufficiently distinct (pairwise)")
    if payload["median_abs_cosine_vs_class"] >= 0.5:
        raise ValueError("lexical controls overlap class direction")
    return payload


def freeze_lexical_controls(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"ok": True, "path": str(path), "file_sha256": digest}
