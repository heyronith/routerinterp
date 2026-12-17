"""T011 representation-validation unit tests. Full analysis is not run here."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from routerinterp.datasets.isolation import (
    TestPartitionSealedError,
    development_path,
    load_development_records,
    load_test_records,
)
from routerinterp.representations.t011 import analysis, execute, io, linear
from routerinterp.representations.t011.spec import (
    BASELINE,
    DIRECTION_METHOD,
    END_OF_CORE_ITERATION,
    FORBIDDEN_PARTITIONS,
    LEXICAL_FIT_SCOPE,
    PROBE_METHOD,
    SESSION_BOTH_CATEGORIES,
)


def test_spec_baseline_and_methods() -> None:
    assert BASELINE == "4772a5616fb36b0d32ea9e126d015a707b26e705"
    assert DIRECTION_METHOD != PROBE_METHOD
    assert END_OF_CORE_ITERATION == 7
    assert "test" in FORBIDDEN_PARTITIONS
    assert "validation" in FORBIDDEN_PARTITIONS
    assert LEXICAL_FIT_SCOPE == "once_per_contrast_iteration_invariant"
    assert SESSION_BOTH_CATEGORIES == ("frustration",)


def test_sealed_test_loader_refuses() -> None:
    with pytest.raises(TestPartitionSealedError):
        load_test_records()
    if development_path().is_file():
        rows = load_development_records(include_validation=False)
        assert rows
        assert all(row.get("partition") == "discovery" for row in rows)


def test_io_refuses_validation_and_test() -> None:
    with pytest.raises(io.T011IsolationError):
        io.refuse_forbidden_partition("validation")
    with pytest.raises(io.T011IsolationError):
        io.refuse_forbidden_partition("test")
    io.refuse_test_path_open()


def test_topic_folds_keep_topics_intact() -> None:
    topics = [f"t{i//14}" for i in range(60 * 14)]
    folds = analysis.topic_folds(topics, n_folds=5, seed=20261216)
    seen_test: set[str] = set()
    for train_idx, test_idx in folds:
        train_topics = {topics[i] for i in train_idx}
        test_topics = {topics[i] for i in test_idx}
        assert train_topics.isdisjoint(test_topics)
        assert len(test_topics) == 12
        seen_test.update(test_topics)
    assert seen_test == set(topics)


def test_difference_of_means_and_logistic_are_distinct() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    x = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    x[y == 1, 0] += 2.0
    direction = linear.unit_difference_of_means(x, y)
    model = linear.fit_logistic(x, y, c_value=1.0)
    assert direction.shape == (8,)
    assert abs(float(np.linalg.norm(direction)) - 1.0) < 1e-8
    scores = linear.logistic_scores(x, model)
    assert linear.auroc(y, scores) > 0.9
    proj = linear.projections(x, direction)
    assert linear.auroc(y, proj) > 0.9


def test_residualization_and_auroc_ties() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    x = np.array([[0.0], [1.0], [0.2], [0.3], [0.4]])
    fit = linear.ols_residualize(y, x)
    assert fit["residuals"].shape == y.shape
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.1, 0.9, 0.9])
    assert linear.auroc(labels, scores) == 1.0


def test_session_contingency_flags_primary_collinearity() -> None:
    categories = np.array(
        ["desperation", "desperation", "relaxation", "frustration", "frustration"]
    )
    sessions = np.array(
        [
            analysis.SESSION_RECOVERED,
            analysis.SESSION_RECOVERED,
            analysis.SESSION_RESUME,
            analysis.SESSION_RECOVERED,
            analysis.SESSION_RESUME,
        ]
    )
    table = analysis.session_contingency(categories, sessions)
    assert table["categories_in_both_sessions"] == ["frustration"]
    assert table["primary_constructs_identifiable_from_session"] is False


def test_execute_source_refuses_test_and_t012() -> None:
    source = inspect.getsource(execute.execute)
    assert "refuse_test_path_open" in source
    assert "t012_started" in source
    assert "allow_dirty=False" in source
    analysis_source = inspect.getsource(analysis._contrast_bundle)
    assert "iteration_invariant" in inspect.getsource(analysis._lexical_block)
    assert 'seed=seed + 100' in analysis_source
    assert "range(N_RECURRENCES)" in analysis_source
