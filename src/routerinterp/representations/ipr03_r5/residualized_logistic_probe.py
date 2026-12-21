"""Genuine nested residualized logistic probe.

The probe fits logistic regression on activation features after activation-space
residualization against TF-IDF principal components. Nuisance fitting,
standardization and logistic C selection are local to the training portion of
each outer or inner fold. Residualized direction projections are not used as
probe scores.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.residual_direction import (
    residualize_features_tfidf_pcs,
)
from routerinterp.representations.ipr03_r1.spec import STAT_PINS
from routerinterp.representations.t011.analysis import topic_folds
from routerinterp.representations.t011_r1.linear import (
    auroc,
    class_balance_weights,
    fit_logistic,
    logistic_scores,
    standardize_apply,
    standardize_fit,
)
from routerinterp.representations.t011_r1.nested import (
    clustered_bootstrap_auroc,
    inner_seed,
    shared_outer_folds,
)
from routerinterp.representations.t011_r1.spec import (
    LOGISTIC_C_GRID,
    N_BOOTSTRAP,
    N_INNER_FOLDS,
)

METHOD = "nested_tfidf_pc_activation_residualized_logistic_probe"
N_PCS = 8


def _index_digest(indices: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(indices, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _select_c_fold_local(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    outer_train_idx: np.ndarray,
    seed: int,
    n_pcs: int,
) -> tuple[float, list[dict[str, Any]]]:
    """Select C on inner topic folds, refitting nuisance terms on inner training."""
    local_topics = [topics[int(i)] for i in outer_train_idx]
    inner = topic_folds(local_topics, n_folds=N_INNER_FOLDS, seed=seed)
    prepared: list[dict[str, Any]] = []
    for inner_train_local, inner_test_local in inner:
        if inner_train_local.size == 0 or inner_test_local.size == 0:
            continue
        inner_train = outer_train_idx[inner_train_local]
        inner_test = outer_train_idx[inner_test_local]
        y_train = labels[inner_train]
        y_test = labels[inner_test]
        if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
            continue
        resid_train, resid_test = residualize_features_tfidf_pcs(
            features,
            texts,
            inner_train,
            inner_test,
            n_pcs=n_pcs,
        )
        mean, scale = standardize_fit(resid_train)
        prepared.append(
            {
                "x_train": standardize_apply(resid_train, mean, scale),
                "x_test": standardize_apply(resid_test, mean, scale),
                "y_train": y_train,
                "y_test": y_test,
                "nuisance_fit_index_sha256": _index_digest(inner_train),
                "validation_index_sha256": _index_digest(inner_test),
                "nuisance_fit_rows": int(inner_train.size),
                "overlap_with_inner_validation": int(
                    len(set(inner_train.tolist()) & set(inner_test.tolist()))
                ),
            }
        )
    best_c = LOGISTIC_C_GRID[0]
    best_score = -1.0
    for c_value in LOGISTIC_C_GRID:
        fold_scores: list[float] = []
        for fold in prepared:
            model = fit_logistic(
                fold["x_train"],
                fold["y_train"],
                c_value=c_value,
                sample_weight=class_balance_weights(fold["y_train"]),
            )
            score = auroc(
                fold["y_test"],
                logistic_scores(fold["x_test"], model),
            )
            if score is not None:
                fold_scores.append(float(score))
        mean_score = float(np.mean(fold_scores)) if fold_scores else -1.0
        if mean_score > best_score + 1e-15 or (
            abs(mean_score - best_score) <= 1e-15 and c_value < best_c
        ):
            best_score = mean_score
            best_c = c_value
    records = [
        {
            "nuisance_fit_index_sha256": fold["nuisance_fit_index_sha256"],
            "validation_index_sha256": fold["validation_index_sha256"],
            "nuisance_fit_rows": fold["nuisance_fit_rows"],
            "overlap_with_inner_validation": fold["overlap_with_inner_validation"],
            "nuisance_fit_scope": "inner_training_rows",
            "standardization_fit_scope": "inner_training_rows",
        }
        for fold in prepared
    ]
    return float(best_c), records


def nested_residualized_logistic_probe(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    n_bootstrap: int = N_BOOTSTRAP,
    bootstrap_seed: int | None = None,
    n_pcs: int = N_PCS,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    outer = folds if folds is not None else shared_outer_folds(topics)
    seed = int(
        STAT_PINS["bootstrap_seed"] if bootstrap_seed is None else bootstrap_seed
    )
    oof = np.full(labels.shape[0], np.nan)
    fold_records: list[dict[str, Any]] = []
    selected: list[float] = []
    for fold_i, (train_idx, test_idx) in enumerate(outer):
        train_idx = np.asarray(train_idx, dtype=np.int64)
        test_idx = np.asarray(test_idx, dtype=np.int64)
        c_value, inner_records = _select_c_fold_local(
            features=features,
            labels=labels,
            topics=topics,
            texts=texts,
            outer_train_idx=train_idx,
            seed=inner_seed(fold_i),
            n_pcs=n_pcs,
        )
        resid_train, resid_test = residualize_features_tfidf_pcs(
            features,
            texts,
            train_idx,
            test_idx,
            n_pcs=n_pcs,
        )
        mean, scale = standardize_fit(resid_train)
        model = fit_logistic(
            standardize_apply(resid_train, mean, scale),
            labels[train_idx],
            c_value=c_value,
            sample_weight=class_balance_weights(labels[train_idx]),
        )
        oof[test_idx] = logistic_scores(
            standardize_apply(resid_test, mean, scale),
            model,
        )
        selected.append(c_value)
        train_topics = {topics[int(i)] for i in train_idx}
        test_topics = {topics[int(i)] for i in test_idx}
        fold_records.append(
            {
                "fold": fold_i,
                "c_value": c_value,
                "n_train": int(train_idx.size),
                "n_test": int(test_idx.size),
                "converged": bool(model["converged"]),
                "n_iter": int(model["n_iter"]),
                "coefficient_count": int(np.asarray(model["coef"]).size),
                "estimator": "l2_logistic_regression",
                "nuisance_fit_index_sha256": _index_digest(train_idx),
                "held_out_index_sha256": _index_digest(test_idx),
                "outer_train_test_index_overlap": int(
                    len(set(train_idx.tolist()) & set(test_idx.tolist()))
                ),
                "outer_train_test_topic_overlap": sorted(train_topics & test_topics),
                "nuisance_fit_scope": "outer_training_rows",
                "standardization_fit_scope": "outer_training_rows",
                "inner_folds": inner_records,
            }
        )
    finite = np.isfinite(oof)
    held = float(auroc(labels[finite], oof[finite])) if finite.any() else float("nan")
    boot = clustered_bootstrap_auroc(
        labels,
        oof,
        topics,
        seed=seed,
        n_bootstrap=int(n_bootstrap),
    )
    scores = oof.tolist()
    return {
        "ok": bool(finite.all() and np.isfinite(held)),
        "computed": True,
        "status": "computed",
        "method": METHOD,
        "estimator": "l2_logistic_regression",
        "result_kind": "genuine_residualized_logistic_probe",
        "genuine_residualized_logistic_probe": True,
        "score_source": (
            "out_of_fold_logistic_regression_scores_on_residualized_activations"
        ),
        "uses_residualized_direction_projection": False,
        "n_pcs": int(n_pcs),
        "auroc": held,
        "ci95_low": boot.get("ci95_low"),
        "ci95_high": boot.get("ci95_high"),
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_seed": seed,
        "bootstrap_cluster": "topic",
        "oof_scores": scores,
        "oof_scores_sha256": hashlib.sha256(
            np.ascontiguousarray(oof, dtype=np.float64).tobytes()
        ).hexdigest(),
        "selected_c": selected,
        "fold_models": fold_records,
        "n_outer_folds": len(outer),
        "topic_grouped_cross_validation": True,
        "fold_local_nuisance_fitting": True,
        "fold_local_preprocessing": True,
        "nuisance_fit_train_only": True,
        "n_finite_scores": int(finite.sum()),
    }
