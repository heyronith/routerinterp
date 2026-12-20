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


def stable_lexical_seed(construct: str, iteration: int | None) -> int:
    """Process-independent seed derived from SHA-256 of construct and iteration."""
    material = f"ipr03-lexical-control|{construct}|{iteration}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big") % (2**31)


def _held_out_lexical_predictability(
    *,
    features: np.ndarray,
    cat_idx: np.ndarray,
    y_lex: np.ndarray,
    score_sub: np.ndarray,
    cols: np.ndarray,
    topics: list[str] | None,
    seed: int,
) -> dict[str, Any]:
    """Topic-held-out correlation of lexical projections with lexical score."""
    from routerinterp.representations.t011.analysis import topic_folds
    from routerinterp.representations.t011_r1.spec import N_OUTER_FOLDS, OUTER_FOLD_SEED

    if topics is None:
        local_topics = [f"row_{i}" for i in range(len(cat_idx))]
        grouping = "row_index"
    else:
        local_topics = [str(topics[int(i)]) for i in cat_idx]
        grouping = "topic"
    n_groups = len(set(local_topics))
    n_folds = min(int(N_OUTER_FOLDS), n_groups)
    if n_folds < 2:
        raise ValueError("held-out lexical predictability requires at least two groups")
    folds = topic_folds(local_topics, n_folds=n_folds, seed=OUTER_FOLD_SEED)
    rng = np.random.Generator(np.random.PCG64(seed))
    held_projection = np.full(len(cat_idx), np.nan)
    fold_rows = []
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        if train_idx.size < 4 or test_idx.size < 2:
            continue
        y_train = y_lex[train_idx]
        if y_train.sum() < 2 or (1 - y_train).sum() < 2:
            continue
        boot = rng.choice(train_idx.size, size=train_idx.size, replace=True)
        feat_b = features[cat_idx][train_idx][boot][:, cols]
        y_b = y_train[boot]
        if y_b.sum() < 2 or (1 - y_b).sum() < 2:
            continue
        direction = unit_difference_of_means(feat_b, y_b)
        held_projection[test_idx] = features[cat_idx][test_idx][:, cols] @ direction
        fold_rows.append(
            {
                "fold": fold_i,
                "n_train": int(train_idx.size),
                "n_test": int(test_idx.size),
            }
        )
    valid = np.isfinite(held_projection)
    if int(valid.sum()) < 4 or float(np.std(held_projection[valid])) == 0.0:
        raise ValueError("held-out lexical predictability could not be evaluated")
    if float(np.std(score_sub[valid])) == 0.0:
        raise ValueError("held-out lexical target is constant")
    correlation = float(np.corrcoef(score_sub[valid], held_projection[valid])[0, 1])
    if not np.isfinite(correlation):
        raise ValueError("held-out lexical predictability is not finite")
    return {
        "held_out_lexical_predictability": correlation,
        "held_out_grouping": grouping,
        "n_held_out": int(valid.sum()),
        "folds": fold_rows,
        "evaluation": "topic_held_out_out_of_fold_projection",
    }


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
    topics: list[str] | None = None,
    require_held_out_predictability: bool = False,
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

    class_dir = (
        unit_difference_of_means(features[cat_idx], labels[cat_idx])
        if (labels[cat_idx].sum() >= 2 and (labels[cat_idx] == 0).sum() >= 2)
        else np.zeros(features.shape[1])
    )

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
        held_out: dict[str, Any] | None = None
        if require_held_out_predictability:
            try:
                held_out = _held_out_lexical_predictability(
                    features=features,
                    cat_idx=cat_idx,
                    y_lex=y_lex,
                    score_sub=score_sub,
                    cols=np.asarray(cols),
                    topics=topics,
                    seed=seed + attempts,
                )
            except ValueError:
                continue
            if float(held_out["held_out_lexical_predictability"]) <= 0.0:
                continue
        entry_held_out = held_out or {}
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
                **entry_held_out,
                "seed": int(seed),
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
        "seed": int(seed),
        "seed_derivation": "sha256_or_explicit",
        "held_out_predictability_required": bool(require_held_out_predictability),
        "activation_iteration": iteration,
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
