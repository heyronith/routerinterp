"""Unit tests for T011-R1 addendum helpers (no permutation rerun)."""

from __future__ import annotations

import numpy as np

from routerinterp.representations.t011_r1.addendum import (
    _topic_to_fold_index,
    evaluate_primary_relaxation_on_rvc,
)
from routerinterp.representations.t011_r1.nested import shared_outer_folds
from routerinterp.representations.t011_r1.safeguards import CloudSafeguards


def test_topic_to_fold_covers_all_topics() -> None:
    topics = [f"t{i // 2}" for i in range(20)]
    mapping = _topic_to_fold_index(topics)
    assert set(mapping) == set(topics)
    folds = shared_outer_folds(topics)
    for fold_i, (_train, test) in enumerate(folds):
        for j in test:
            assert mapping[topics[int(j)]] == fold_i


def test_evaluate_primary_direction_transfer_shapes() -> None:
    rng = np.random.default_rng(0)
    n, d = 40, 8
    topics = [f"t{i // 4}" for i in range(n)]
    labels = np.array([i % 2 for i in range(n)], dtype=int)
    categories = np.array(
        ["relaxation" if y else "calmness" for y in labels]
    )
    features = rng.normal(size=(n, d))
    fold_dirs = [rng.normal(size=d).tolist() for _ in range(5)]
    full = rng.normal(size=d).tolist()
    tfidf = rng.normal(size=n)
    out = evaluate_primary_relaxation_on_rvc(
        features_by_iter=features,
        labels=labels,
        topics=topics,
        categories=categories,
        primary_topics=topics,
        fold_directions=fold_dirs,
        full_direction=full,
        tfidf_oof=tfidf,
        iteration=0,
    )
    assert out["n"] == n
    assert len(out["oof_projections"]) == n
    assert len(out["full_discovery_projections"]) == n
    assert "oof" in out["projection_ranges"]
    assert "full_discovery" in out["projection_ranges"]
    assert "residual_auroc" in out["lexical_adjusted"]


def test_permutation_map_helper_exported() -> None:
    assert CloudSafeguards.is_permutation_map_stage("permutation_map")
