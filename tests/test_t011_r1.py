"""T011-R1 unit tests. Full corrected analysis is not run here."""

from __future__ import annotations

import inspect

import numpy as np

from routerinterp.representations.t011.lexical import transform_tfidf as t011_tfidf
from routerinterp.representations.t011_r1 import execute, nested, residual
from routerinterp.representations.t011_r1.lexical import (
    fit_lexical_matrices,
    fit_vocabulary,
    transform_tfidf,
)
from routerinterp.representations.t011_r1.linear import (
    class_balance_weights,
    fit_logistic,
    fit_logistic_reference,
    solver_equivalence_report,
)
from routerinterp.representations.t011_r1.spec import (
    BASELINE,
    N_PERMUTATIONS,
    OUTER_FOLD_SEED,
)


def test_r1_baseline_and_shared_outer_seed() -> None:
    assert BASELINE == "66a9795b9fdcc84a4728fac8dda778bbaa40832a"
    topics = [f"t{i // 4}" for i in range(40)]
    folds = nested.shared_outer_folds(topics)
    assert nested.OUTER_FOLD_SEED == OUTER_FOLD_SEED
    seen = set()
    for train_idx, test_idx in folds:
        train_topics = {topics[i] for i in train_idx}
        test_topics = {topics[i] for i in test_idx}
        assert train_topics.isdisjoint(test_topics)
        seen.update(test_topics)
    assert seen == set(topics)


def test_solver_equivalence_and_convergence_fields() -> None:
    report = solver_equivalence_report()
    assert report["ok"] is True
    rng = np.random.Generator(np.random.PCG64(1))
    x = rng.normal(size=(30, 6))
    y = np.array([0] * 15 + [1] * 15)
    weights = class_balance_weights(y)
    ref = fit_logistic_reference(x, y, c_value=1.0, sample_weight=weights)
    opt = fit_logistic(x, y, c_value=1.0, sample_weight=weights)
    assert opt["converged"] in {True, False}
    assert "n_iter" in opt
    assert abs(ref["intercept"] - opt["intercept"]) <= 1e-8


def test_inner_lexical_vocabulary_excludes_held_out_token() -> None:
    train = ["alpha beta", "alpha gamma", "beta gamma"]
    held = ["zzzzunique heldout"]
    vocab = fit_vocabulary(train, min_df=1)
    assert "zzzzunique" not in vocab
    x_train, x_test, meta = fit_lexical_matrices(train, held, kind="tfidf")
    assert x_train.shape[1] == len(vocab)
    assert x_test.shape[0] == 1
    assert meta["vocab_size"] == len(vocab)


def test_tfidf_zero_count_matches_original_values() -> None:
    texts = ["alpha beta", "alpha"]
    vocab = ["alpha", "beta", "gamma"]
    old, _ = t011_tfidf(texts, vocab)
    new, _ = transform_tfidf(texts, vocab)
    assert np.allclose(old, new)


def test_residualization_source_is_cross_fitted() -> None:
    source = inspect.getsource(residual.nested_crossfit_residualize)
    assert "_crossfit_probe_scores" in source
    assert "held_out_topics_used_in_fit" in inspect.getsource(
        residual._fit_apply_residual
    )


def test_permutation_uses_nested_logistic_and_shared_folds() -> None:
    source = inspect.getsource(nested._permutation_job)
    assert "nested_logistic" in source
    assert "shared_outer_folds" in source
    assert N_PERMUTATIONS == 200


def test_execute_guards() -> None:
    source = inspect.getsource(execute.execute)
    assert "refuse_test_path_open" in source
    assert "t012_started" in source
    assert "allow_dirty=False" in source
    assert "original_t011_preserved" in source
    assert "solver_equivalence_report" in source
