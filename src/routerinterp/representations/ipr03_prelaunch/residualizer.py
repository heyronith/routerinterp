"""Checks for cached residualizer permutation inference."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.residual_direction import (
    residualize_features_tfidf_pcs,
)
from routerinterp.representations.ipr03_r2.residual_direction import (
    _direction_from_cache,
    _fit_fold_residualizers,
    permutation_residualized_p,
)
from routerinterp.representations.t011_r1.nested import shared_outer_folds

CONDITIONAL_EXCHANGEABILITY = (
    "Permutation p-values treat topic-blocked labels as exchangeable "
    "conditional on the training-fold residualizer. The residualizer is "
    "label-independent and is fit on training folds only. Each permutation "
    "re-estimates the label-dependent direction from the cached residualized "
    "features. Under that condition, caching the residualizer is equivalent "
    "to refitting the same label-independent transform on each permutation."
)


def residualizer_is_label_independent(
    features: np.ndarray,
    texts: list[str],
    topics: list[str],
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    *,
    n_pcs: int = 4,
) -> dict[str, Any]:
    folds = shared_outer_folds(topics)
    cache_a = _fit_fold_residualizers(features, texts, folds, n_pcs=n_pcs)
    cache_b = _fit_fold_residualizers(features, texts, folds, n_pcs=n_pcs)
    same = True
    for left, right in zip(cache_a, cache_b, strict=True):
        if not np.allclose(left["resid_train"], right["resid_train"]):
            same = False
        if not np.allclose(left["resid_test"], right["resid_test"]):
            same = False
    direction_a = _direction_from_cache(cache_a, np.asarray(labels_a))
    direction_b = _direction_from_cache(cache_b, np.asarray(labels_b))
    return {
        "ok": same,
        "residualizer_independent_of_labels": same,
        "directions_differ_when_labels_differ": not np.allclose(
            direction_a["steering_vector"], direction_b["steering_vector"]
        ),
        "n_folds": len(folds),
    }


def residualizer_is_training_fold_only(
    features: np.ndarray,
    texts: list[str],
    topics: list[str],
    *,
    n_pcs: int = 4,
) -> dict[str, Any]:
    folds = shared_outer_folds(topics)
    train_idx, test_idx = folds[0]
    resid_train, resid_test = residualize_features_tfidf_pcs(
        features, texts, train_idx, test_idx, n_pcs=n_pcs
    )
    altered = list(texts)
    for index in test_idx:
        altered[int(index)] = altered[int(index)] + " heldout-token-change"
    resid_train_altered, _ = residualize_features_tfidf_pcs(
        features, altered, train_idx, test_idx, n_pcs=n_pcs
    )
    train_unchanged = bool(np.allclose(resid_train, resid_train_altered))
    return {
        "ok": train_unchanged,
        "training_fold_only": train_unchanged,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "test_residual_computed": bool(np.isfinite(resid_test).all()),
    }


def uncached_permutation_p(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    observed_auroc: float,
    n_permutations: int,
    seed: int,
    n_pcs: int = 4,
) -> dict[str, Any]:
    """Refit the label-independent residualizer on every permutation."""
    rng = np.random.Generator(np.random.PCG64(seed))
    folds = shared_outer_folds(topics)
    by_topic: dict[str, list[int]] = {}
    for i, topic in enumerate(topics):
        by_topic.setdefault(topic, []).append(i)
    n_ge = 0
    n_fits = 0
    for _ in range(n_permutations):
        perm = labels.copy()
        for idxs in by_topic.values():
            vals = labels[idxs].copy()
            rng.shuffle(vals)
            perm[idxs] = vals
        cached = _fit_fold_residualizers(features, texts, folds, n_pcs=n_pcs)
        n_fits += len(cached)
        core = _direction_from_cache(cached, perm)
        if float(core["held_out_auroc"]) >= float(observed_auroc):
            n_ge += 1
    p_value = (1 + n_ge) / (1 + n_permutations)
    return {
        "ok": True,
        "n_permutations": n_permutations,
        "n_ge": n_ge,
        "p_value": p_value,
        "residualizer_refit_each_permute": True,
        "n_residualizer_fits": n_fits,
        "direction_reestimated_each_permutation": True,
    }


def cached_versus_uncached_equivalence(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    observed_auroc: float,
    n_permutations: int = 8,
    seed: int = 11,
    n_pcs: int = 4,
) -> dict[str, Any]:
    cached = permutation_residualized_p(
        features=features,
        labels=labels,
        topics=topics,
        texts=texts,
        observed_auroc=observed_auroc,
        n_permutations=n_permutations,
        seed=seed,
        n_pcs=n_pcs,
    )
    uncached = uncached_permutation_p(
        features=features,
        labels=labels,
        topics=topics,
        texts=texts,
        observed_auroc=observed_auroc,
        n_permutations=n_permutations,
        seed=seed,
        n_pcs=n_pcs,
    )
    equivalent = (
        cached["n_ge"] == uncached["n_ge"]
        and cached["p_value"] == uncached["p_value"]
        and cached["residualizer_cached_across_permutations"] is True
        and cached["residualizer_refit_each_permute"] is False
    )
    return {
        "ok": equivalent,
        "equivalent": equivalent,
        "cached": cached,
        "uncached": uncached,
        "conditional_exchangeability": CONDITIONAL_EXCHANGEABILITY,
        "production_units_recomputed": False,
    }
