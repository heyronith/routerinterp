"""Shared-fold nested logistic, direction, bootstrap, and permutation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.representations.t011.analysis import topic_folds
from routerinterp.representations.t011_r1.lexical import fit_lexical_matrices
from routerinterp.representations.t011_r1.linear import (
    accuracy,
    auroc,
    class_balance_weights,
    cosine,
    fit_logistic,
    logistic_proba,
    logistic_scores,
    projections,
    standardize_apply,
    standardize_fit,
    unit_difference_of_means,
)
from routerinterp.representations.t011_r1.spec import (
    BOOTSTRAP_SEED,
    INNER_FOLD_SEED_STRIDE,
    LOGISTIC_C_GRID,
    N_BOOTSTRAP,
    N_INNER_FOLDS,
    N_OUTER_FOLDS,
    N_PERMUTATIONS,
    OUTER_FOLD_SEED,
    PERMUTATION_SEED,
)


def inner_seed(fold_i: int) -> int:
    return OUTER_FOLD_SEED + INNER_FOLD_SEED_STRIDE * (fold_i + 1)


def shared_outer_folds(topics: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    return topic_folds(topics, n_folds=N_OUTER_FOLDS, seed=OUTER_FOLD_SEED)


def _select_c_from_matrices(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    seed: int,
) -> tuple[float, list[dict[str, Any]]]:
    folds = topic_folds(topics, n_folds=N_INNER_FOLDS, seed=seed)
    best_c = LOGISTIC_C_GRID[0]
    best_score = -1.0
    diagnostics: list[dict[str, Any]] = []
    for c_value in LOGISTIC_C_GRID:
        fold_scores: list[float] = []
        for train_idx, test_idx in folds:
            if train_idx.size == 0 or test_idx.size == 0:
                continue
            y_train = labels[train_idx]
            y_test = labels[test_idx]
            if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
                continue
            mean, scale = standardize_fit(features[train_idx])
            model = fit_logistic(
                standardize_apply(features[train_idx], mean, scale),
                y_train,
                c_value=c_value,
                sample_weight=class_balance_weights(y_train),
            )
            diagnostics.append(
                {
                    "c_value": c_value,
                    "converged": model["converged"],
                    "n_iter": model["n_iter"],
                }
            )
            score = auroc(
                y_test,
                logistic_scores(
                    standardize_apply(features[test_idx], mean, scale), model
                ),
            )
            if score is not None:
                fold_scores.append(score)
        mean_score = float(np.mean(fold_scores)) if fold_scores else -1.0
        if mean_score > best_score + 1e-15 or (
            abs(mean_score - best_score) <= 1e-15 and c_value < best_c
        ):
            best_score = mean_score
            best_c = c_value
    return float(best_c), diagnostics


def select_c_activation(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    seed: int,
) -> tuple[float, list[dict[str, Any]]]:
    return _select_c_from_matrices(features, labels, topics, seed=seed)


def select_c_lexical(
    texts: list[str],
    labels: np.ndarray,
    topics: list[str],
    *,
    kind: str,
    seed: int,
) -> tuple[float, list[dict[str, Any]]]:
    folds = topic_folds(topics, n_folds=N_INNER_FOLDS, seed=seed)
    best_c = LOGISTIC_C_GRID[0]
    best_score = -1.0
    diagnostics: list[dict[str, Any]] = []
    for c_value in LOGISTIC_C_GRID:
        fold_scores: list[float] = []
        for train_idx, test_idx in folds:
            if train_idx.size == 0 or test_idx.size == 0:
                continue
            y_train = labels[train_idx]
            y_test = labels[test_idx]
            if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
                continue
            train_texts = [texts[i] for i in train_idx]
            test_texts = [texts[i] for i in test_idx]
            x_train_raw, x_test_raw, _meta = fit_lexical_matrices(
                train_texts, test_texts, kind=kind
            )
            mean, scale = standardize_fit(x_train_raw)
            model = fit_logistic(
                standardize_apply(x_train_raw, mean, scale),
                y_train,
                c_value=c_value,
                sample_weight=class_balance_weights(y_train),
            )
            diagnostics.append(
                {
                    "c_value": c_value,
                    "converged": model["converged"],
                    "n_iter": model["n_iter"],
                    "vocab_fit_rows": int(train_idx.size),
                }
            )
            score = auroc(
                y_test,
                logistic_scores(
                    standardize_apply(x_test_raw, mean, scale), model
                ),
            )
            if score is not None:
                fold_scores.append(score)
        mean_score = float(np.mean(fold_scores)) if fold_scores else -1.0
        if mean_score > best_score + 1e-15 or (
            abs(mean_score - best_score) <= 1e-15 and c_value < best_c
        ):
            best_score = mean_score
            best_c = c_value
    return float(best_c), diagnostics


def nested_logistic(
    labels: np.ndarray,
    topics: list[str],
    *,
    features: np.ndarray | None = None,
    texts: list[str] | None = None,
    lexical: str | None = None,
    keep_models: bool = False,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    outer = folds if folds is not None else shared_outer_folds(topics)
    oof_scores = np.full(labels.shape[0], np.nan)
    oof_proba = np.full(labels.shape[0], np.nan)
    selected: list[float] = []
    fold_models: list[dict[str, Any]] = []
    solver_rows: list[dict[str, Any]] = []
    for fold_i, (train_idx, test_idx) in enumerate(outer):
        train_topics = [topics[i] for i in train_idx]
        vocab_meta: dict[str, Any] = {}
        if lexical is None:
            assert features is not None
            x_train_raw = features[train_idx]
            x_test_raw = features[test_idx]
            c_value, diag = select_c_activation(
                x_train_raw,
                labels[train_idx],
                train_topics,
                seed=inner_seed(fold_i),
            )
        else:
            assert texts is not None
            train_texts = [texts[i] for i in train_idx]
            test_texts = [texts[i] for i in test_idx]
            c_value, diag = select_c_lexical(
                train_texts,
                labels[train_idx],
                train_topics,
                kind=lexical,
                seed=inner_seed(fold_i),
            )
            x_train_raw, x_test_raw, vocab_meta = fit_lexical_matrices(
                train_texts, test_texts, kind=lexical
            )
        solver_rows.extend(diag)
        selected.append(c_value)
        mean, scale = standardize_fit(x_train_raw)
        model = fit_logistic(
            standardize_apply(x_train_raw, mean, scale),
            labels[train_idx],
            c_value=c_value,
            sample_weight=class_balance_weights(labels[train_idx]),
        )
        solver_rows.append(
            {
                "c_value": c_value,
                "converged": model["converged"],
                "n_iter": model["n_iter"],
                "stage": "outer_fit",
            }
        )
        oof_scores[test_idx] = logistic_scores(
            standardize_apply(x_test_raw, mean, scale), model
        )
        oof_proba[test_idx] = logistic_proba(
            standardize_apply(x_test_raw, mean, scale), model
        )
        record: dict[str, Any] = {
            "fold": fold_i,
            "c_value": c_value,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "converged": model["converged"],
            "n_iter": model["n_iter"],
            "max_abs_step": model["max_abs_step"],
        }
        if keep_models:
            record["intercept"] = model["intercept"]
            record["coef"] = model["coef"]
            record["standardize_mean"] = mean.tolist()
            record["standardize_scale"] = scale.tolist()
            record["method"] = model["method"]
        if vocab_meta:
            record["vocab_size"] = vocab_meta["vocab_size"]
        fold_models.append(record)
    return {
        "oof_scores": oof_scores,
        "oof_proba": oof_proba,
        "auroc": auroc(labels, oof_scores),
        "accuracy": accuracy(labels, oof_proba),
        "selected_c": selected,
        "modal_c": float(max(set(selected), key=selected.count)),
        "fold_models": fold_models,
        "solver": {
            "n_fits": len(solver_rows),
            "n_converged": int(sum(1 for row in solver_rows if row["converged"])),
            "n_not_converged": int(
                sum(1 for row in solver_rows if not row["converged"])
            ),
        },
        "outer_fold_seed": OUTER_FOLD_SEED,
    }


def nested_direction(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    outer = folds if folds is not None else shared_outer_folds(topics)
    oof_proj = np.full(labels.shape[0], np.nan)
    directions: list[np.ndarray] = []
    for train_idx, test_idx in outer:
        direction = unit_difference_of_means(features[train_idx], labels[train_idx])
        directions.append(direction)
        oof_proj[test_idx] = projections(features[test_idx], direction)
    full_direction = unit_difference_of_means(features, labels)
    pairwise = [
        cosine(directions[i], directions[j])
        for i in range(len(directions))
        for j in range(i + 1, len(directions))
    ]
    vs_full = [cosine(direction, full_direction) for direction in directions]
    return {
        "oof_projections": oof_proj,
        "auroc": auroc(labels, oof_proj),
        "directions": directions,
        "full_direction": full_direction,
        "mean_pairwise_cosine": float(np.mean(pairwise)) if pairwise else None,
        "mean_cosine_to_full": float(np.mean(vs_full)) if vs_full else None,
        "min_pairwise_cosine": float(np.min(pairwise)) if pairwise else None,
        "outer_fold_seed": OUTER_FOLD_SEED,
    }


def clustered_bootstrap_auroc(
    labels: np.ndarray,
    scores: np.ndarray,
    topics: list[str],
    *,
    seed: int = BOOTSTRAP_SEED,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    unique = sorted(set(topics))
    topic_array = np.asarray(topics)
    topic_index = {
        topic: np.flatnonzero(topic_array == topic) for topic in unique
    }
    finite = np.isfinite(scores)
    stats: list[float] = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([topic_index[str(topic)] for topic in sampled])
        keep = finite[idx]
        value = auroc(labels[idx][keep], scores[idx][keep])
        if value is not None:
            stats.append(value)
    arr = np.asarray(stats, dtype=float)
    return {
        "n_bootstrap": int(arr.size),
        "mean": float(arr.mean()) if arr.size else None,
        "ci95_low": float(np.quantile(arr, 0.025)) if arr.size else None,
        "ci95_high": float(np.quantile(arr, 0.975)) if arr.size else None,
        "seed": seed,
    }


def paired_bootstrap_auroc_difference(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    topics: list[str],
    *,
    seed: int,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    unique = sorted(set(topics))
    topic_array = np.asarray(topics)
    topic_index = {
        topic: np.flatnonzero(topic_array == topic) for topic in unique
    }
    finite = np.isfinite(scores_a) & np.isfinite(scores_b)
    stats: list[float] = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([topic_index[str(topic)] for topic in sampled])
        keep = finite[idx]
        left = auroc(labels[idx][keep], scores_a[idx][keep])
        right = auroc(labels[idx][keep], scores_b[idx][keep])
        if left is not None and right is not None:
            stats.append(left - right)
    arr = np.asarray(stats, dtype=float)
    observed_left = auroc(labels[finite], scores_a[finite])
    observed_right = auroc(labels[finite], scores_b[finite])
    observed = (
        None
        if observed_left is None or observed_right is None
        else float(observed_left - observed_right)
    )
    return {
        "n_bootstrap": int(arr.size),
        "observed_difference": observed,
        "mean": float(arr.mean()) if arr.size else None,
        "ci95_low": float(np.quantile(arr, 0.025)) if arr.size else None,
        "ci95_high": float(np.quantile(arr, 0.975)) if arr.size else None,
        "seed": seed,
        "paired": True,
        "cluster": "topic",
    }


def permute_within_topic(
    labels: np.ndarray, topics: list[str], rng: np.random.Generator
) -> np.ndarray:
    out = labels.copy()
    topic_array = np.asarray(topics)
    for topic in sorted(set(topics)):
        idx = np.flatnonzero(topic_array == topic)
        out[idx] = rng.permutation(out[idx])
    return out


def _permutation_job(payload: dict[str, Any]) -> dict[str, Any]:
    labels = np.asarray(payload["labels"], dtype=int)
    topics = list(payload["topics"])
    features = np.asarray(payload["features"], dtype=float)
    rng = np.random.Generator(np.random.PCG64(int(payload["seed"])))
    perm = permute_within_topic(labels, topics, rng)
    folds = shared_outer_folds(topics)
    nested = nested_logistic(
        perm, topics, features=features, folds=folds, keep_models=False
    )
    direction = nested_direction(features, perm, topics, folds=folds)
    return {
        "index": int(payload["index"]),
        "probe_auroc": nested["auroc"],
        "direction_auroc": direction["auroc"],
        "selected_c": nested["selected_c"],
        "solver": nested["solver"],
        "outer_fold_seed": nested["outer_fold_seed"],
    }


class CheckpointBoundaryStop(RuntimeError):
    """Raised after a safe checkpoint when a stop flag is present."""


def permutation_pvalues(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    observed_probe: float,
    observed_direction: float,
    seed: int = PERMUTATION_SEED,
    n_permutations: int = N_PERMUTATIONS,
    n_workers: int,
    progress_prefix: str,
    checkpoint_root: Path | None = None,
    contrast_name: str | None = None,
    iteration: int | None = None,
    stop_path: Path | None = None,
    progress_file: Path | None = None,
    job_runner: Any | None = None,
    batch_runner: Any | None = None,
) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from routerinterp.representations.t011_r1.checkpoints import (
        atomic_write_json,
        load_completed_permutations,
        permutation_checkpoint_path,
    )
    from routerinterp.representations.t011_r1.progress import write_progress

    jobs = [
        {
            "index": i,
            "seed": seed + i,
            "labels": labels,
            "topics": topics,
            "features": features,
        }
        for i in range(n_permutations)
    ]
    completed: dict[int, dict[str, Any]] = {}
    if (
        checkpoint_root is not None
        and contrast_name is not None
        and iteration is not None
    ):
        completed = load_completed_permutations(
            checkpoint_root, contrast_name, iteration
        )
    rows: list[dict[str, Any]] = [completed[i] for i in sorted(completed)]
    pending = [job for job in jobs if int(job["index"]) not in completed]
    runner = job_runner or _permutation_job

    def _record(row: dict[str, Any]) -> None:
        rows.append(row)
        if (
            checkpoint_root is not None
            and contrast_name is not None
            and iteration is not None
        ):
            atomic_write_json(
                permutation_checkpoint_path(
                    checkpoint_root, contrast_name, iteration, int(row["index"])
                ),
                row,
                compact=True,
            )
        done = len(rows)
        if (
            progress_file is not None
            and contrast_name is not None
            and iteration is not None
        ):
            write_progress(
                progress_file,
                contrast=contrast_name,
                iteration=iteration,
                completed_permutations=done,
                n_permutations=n_permutations,
                n_workers=n_workers,
                stage="permutation",
            )
        if done == 1 or done % 10 == 0 or done == n_permutations:
            print(
                f"{progress_prefix} permutation {done}/{n_permutations}",
                flush=True,
            )
        if stop_path is not None and stop_path.is_file():
            raise CheckpointBoundaryStop(
                "stop requested after persisted permutation checkpoint"
            )

    if not pending:
        pass
    elif batch_runner is not None:
        for row in batch_runner(pending):
            _record(row)
    elif n_workers <= 1 or job_runner is not None:
        for job in pending:
            _record(runner(job))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_permutation_job, job) for job in pending]
            try:
                for future in as_completed(futures):
                    _record(future.result())
            except CheckpointBoundaryStop:
                for future in futures:
                    future.cancel()
                raise
    rows = sorted(rows, key=lambda item: item["index"])
    if len(rows) != n_permutations:
        raise RuntimeError("permutation block is incomplete")
    probe_null = np.asarray(
        [row["probe_auroc"] for row in rows if row["probe_auroc"] is not None],
        dtype=float,
    )
    direction_null = np.asarray(
        [
            row["direction_auroc"]
            for row in rows
            if row["direction_auroc"] is not None
        ],
        dtype=float,
    )

    def _p(observed: float, null: np.ndarray) -> dict[str, Any]:
        n_ge = int(np.sum(null >= observed - 1e-15))
        return {
            "n_permutations": int(null.size),
            "p_value": float((1.0 + n_ge) / (1.0 + float(null.size))),
            "null_mean": float(null.mean()) if null.size else None,
            "null_p95": float(np.quantile(null, 0.95)) if null.size else None,
        }

    probe = _p(observed_probe, probe_null)
    direction = _p(observed_direction, direction_null)
    probe.update(
        {
            "seed": seed,
            "scheme": "within_topic_label_permutation",
            "hyperparameter_selection": "symmetric_nested_inner_auroc",
            "outer_fold_seed": OUTER_FOLD_SEED,
        }
    )
    direction.update(
        {
            "seed": seed,
            "scheme": "within_topic_label_permutation",
            "outer_fold_seed": OUTER_FOLD_SEED,
        }
    )
    return {"probe": probe, "direction": direction, "rows": rows}
