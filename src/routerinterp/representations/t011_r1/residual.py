"""Strictly nested cross-fitted residualization."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.datasets.vad import residualize_discovery_only
from routerinterp.representations.t011.analysis import topic_folds
from routerinterp.representations.t011.linear import apply_ols
from routerinterp.representations.t011_r1.lexical import fit_lexical_matrices
from routerinterp.representations.t011_r1.linear import (
    auroc,
    class_balance_weights,
    fit_logistic,
    logistic_scores,
    projections,
    standardize_apply,
    standardize_fit,
    unit_difference_of_means,
)
from routerinterp.representations.t011_r1.nested import (
    inner_seed,
    select_c_activation,
    select_c_lexical,
    shared_outer_folds,
)
from routerinterp.representations.t011_r1.spec import N_INNER_FOLDS


def _crossfit_probe_scores(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    train_idx: np.ndarray,
    *,
    fold_i: int,
) -> np.ndarray:
    scores = np.full(train_idx.size, np.nan)
    local_topics = [topics[i] for i in train_idx]
    inner = topic_folds(local_topics, n_folds=N_INNER_FOLDS, seed=inner_seed(fold_i))
    train_topics = [topics[i] for i in train_idx]
    c_value, _diag = select_c_activation(
        features[train_idx],
        labels[train_idx],
        train_topics,
        seed=inner_seed(fold_i),
    )
    for inner_train, inner_test in inner:
        global_train = train_idx[inner_train]
        global_test = train_idx[inner_test]
        mean, scale = standardize_fit(features[global_train])
        model = fit_logistic(
            standardize_apply(features[global_train], mean, scale),
            labels[global_train],
            c_value=c_value,
            sample_weight=class_balance_weights(labels[global_train]),
        )
        scores[inner_test] = logistic_scores(
            standardize_apply(features[global_test], mean, scale), model
        )
    return scores


def _crossfit_direction_scores(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    train_idx: np.ndarray,
    *,
    fold_i: int,
) -> np.ndarray:
    scores = np.full(train_idx.size, np.nan)
    local_topics = [topics[i] for i in train_idx]
    inner = topic_folds(local_topics, n_folds=N_INNER_FOLDS, seed=inner_seed(fold_i))
    for inner_train, inner_test in inner:
        global_train = train_idx[inner_train]
        global_test = train_idx[inner_test]
        direction = unit_difference_of_means(
            features[global_train], labels[global_train]
        )
        scores[inner_test] = projections(features[global_test], direction)
    return scores


def _crossfit_tfidf_scores(
    texts: list[str],
    labels: np.ndarray,
    topics: list[str],
    train_idx: np.ndarray,
    *,
    fold_i: int,
) -> np.ndarray:
    scores = np.full(train_idx.size, np.nan)
    local_topics = [topics[i] for i in train_idx]
    inner = topic_folds(local_topics, n_folds=N_INNER_FOLDS, seed=inner_seed(fold_i))
    train_texts_all = [texts[i] for i in train_idx]
    train_topics = [topics[i] for i in train_idx]
    c_value, _diag = select_c_lexical(
        train_texts_all,
        labels[train_idx],
        train_topics,
        kind="tfidf",
        seed=inner_seed(fold_i),
    )
    for inner_train, inner_test in inner:
        global_train = train_idx[inner_train]
        global_test = train_idx[inner_test]
        train_texts = [texts[i] for i in global_train]
        test_texts = [texts[i] for i in global_test]
        x_train, x_test, _meta = fit_lexical_matrices(
            train_texts, test_texts, kind="tfidf"
        )
        mean, scale = standardize_fit(x_train)
        model = fit_logistic(
            standardize_apply(x_train, mean, scale),
            labels[global_train],
            c_value=c_value,
            sample_weight=class_balance_weights(labels[global_train]),
        )
        scores[inner_test] = logistic_scores(
            standardize_apply(x_test, mean, scale), model
        )
    return scores


def _fit_apply_residual(
    train_targets: np.ndarray,
    test_targets: np.ndarray,
    train_cov: np.ndarray,
    test_cov: np.ndarray,
    train_missing: np.ndarray | None,
    test_missing: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    train_keep = np.isfinite(train_targets)
    test_keep = np.isfinite(test_targets)
    if train_missing is not None:
        train_keep = train_keep & ~train_missing
    if test_missing is not None:
        test_keep = test_keep & ~test_missing
    residual = np.full(test_targets.shape[0], np.nan)
    fit_record: dict[str, Any] = {"ok": False}
    if int(train_keep.sum()) <= train_cov.shape[1] + 1:
        return residual, fit_record
    partitions = ["discovery"] * int(train_keep.sum())
    fit = residualize_discovery_only(
        train_targets[train_keep], train_cov[train_keep], partitions
    )
    residual[test_keep] = apply_ols(
        test_targets[test_keep], test_cov[test_keep], fit
    )
    fit_record = {
        "ok": True,
        "intercept": fit["intercept"],
        "coefficients": fit["coefficients"],
        "n_train": int(train_keep.sum()),
        "n_test": int(test_keep.sum()),
        "held_out_topics_used_in_fit": False,
    }
    return residual, fit_record


def nested_crossfit_residualize(
    *,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    probe_oof: np.ndarray,
    direction_oof: np.ndarray,
    features: np.ndarray,
    vad: np.ndarray,
    vad_missing: np.ndarray,
    style: np.ndarray,
    tfidf_oof: np.ndarray,
) -> dict[str, Any]:
    folds = shared_outer_folds(topics)
    probe_resid = {
        "vad": np.full(labels.shape[0], np.nan),
        "style_length": np.full(labels.shape[0], np.nan),
        "tfidf_score": np.full(labels.shape[0], np.nan),
    }
    direction_resid = {
        "vad": np.full(labels.shape[0], np.nan),
        "style_length": np.full(labels.shape[0], np.nan),
        "tfidf_score": np.full(labels.shape[0], np.nan),
    }
    fold_fits: list[dict[str, Any]] = []
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        cf_probe = _crossfit_probe_scores(
            features, labels, topics, train_idx, fold_i=fold_i
        )
        cf_direction = _crossfit_direction_scores(
            features, labels, topics, train_idx, fold_i=fold_i
        )
        cf_tfidf = _crossfit_tfidf_scores(
            texts, labels, topics, train_idx, fold_i=fold_i
        )
        train_missing = vad_missing[train_idx]
        test_missing = vad_missing[test_idx]
        probe_vad, fit_pv = _fit_apply_residual(
            cf_probe,
            probe_oof[test_idx],
            vad[train_idx],
            vad[test_idx],
            train_missing,
            test_missing,
        )
        probe_style, fit_ps = _fit_apply_residual(
            cf_probe,
            probe_oof[test_idx],
            style[train_idx],
            style[test_idx],
            None,
            None,
        )
        probe_lex, fit_pl = _fit_apply_residual(
            cf_probe,
            probe_oof[test_idx],
            cf_tfidf.reshape(-1, 1),
            tfidf_oof[test_idx].reshape(-1, 1),
            ~np.isfinite(cf_tfidf),
            ~np.isfinite(tfidf_oof[test_idx]),
        )
        dir_vad, fit_dv = _fit_apply_residual(
            cf_direction,
            direction_oof[test_idx],
            vad[train_idx],
            vad[test_idx],
            train_missing,
            test_missing,
        )
        dir_style, fit_ds = _fit_apply_residual(
            cf_direction,
            direction_oof[test_idx],
            style[train_idx],
            style[test_idx],
            None,
            None,
        )
        dir_lex, fit_dl = _fit_apply_residual(
            cf_direction,
            direction_oof[test_idx],
            cf_tfidf.reshape(-1, 1),
            tfidf_oof[test_idx].reshape(-1, 1),
            ~np.isfinite(cf_tfidf),
            ~np.isfinite(tfidf_oof[test_idx]),
        )
        probe_resid["vad"][test_idx] = probe_vad
        probe_resid["style_length"][test_idx] = probe_style
        probe_resid["tfidf_score"][test_idx] = probe_lex
        direction_resid["vad"][test_idx] = dir_vad
        direction_resid["style_length"][test_idx] = dir_style
        direction_resid["tfidf_score"][test_idx] = dir_lex
        fold_fits.append(
            {
                "fold": fold_i,
                "probe": {"vad": fit_pv, "style_length": fit_ps, "tfidf": fit_pl},
                "direction": {
                    "vad": fit_dv,
                    "style_length": fit_ds,
                    "tfidf": fit_dl,
                },
            }
        )

    def _pack(values: np.ndarray) -> dict[str, Any]:
        finite = np.isfinite(values)
        return {
            "oof_residuals": values,
            "auroc": auroc(labels[finite], values[finite]),
            "n_finite": int(finite.sum()),
        }

    return {
        "probe": {key: _pack(val) for key, val in probe_resid.items()},
        "direction": {key: _pack(val) for key, val in direction_resid.items()},
        "fold_fits": fold_fits,
        "n_vad_missing": int(vad_missing.sum()),
        "imputed": False,
        "cross_fitted": True,
        "outer_held_out_topics_in_residualization_fit": False,
    }
