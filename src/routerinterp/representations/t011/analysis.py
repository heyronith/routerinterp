"""Nested topic-grouped T011 analysis. Discovery only."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from routerinterp.datasets.vad import residualize_discovery_only
from routerinterp.representations.spec import N_RECURRENCES
from routerinterp.representations.t011.lexical import (
    fit_vocabulary,
    stylistic_matrix,
    transform_bow,
    transform_tfidf,
    vad_matrix,
)
from routerinterp.representations.t011.linear import (
    accuracy,
    apply_ols,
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
from routerinterp.representations.t011.spec import (
    AFFECTIVE_CATEGORIES,
    ANALYSIS_SEED,
    BOOTSTRAP_SEED,
    CHANCE_AUROC,
    END_OF_CORE_ITERATION,
    EXPLORATORY_CONSTRUCTS,
    LOGISTIC_C_GRID,
    N_BOOTSTRAP,
    N_INNER_FOLDS,
    N_OUTER_FOLDS,
    N_PERMUTATIONS,
    NATURAL_RANGE_PERCENTILES,
    PERMUTATION_SEED,
    PRIMARY_CONSTRUCTS,
    PRIMARY_NEUTRAL_CATEGORY,
    RELATED_DISCRIMINANT_PAIRS,
    REPORTING_ALPHA,
    SESSION_BOTH_CATEGORIES,
    SESSION_RECOVERED,
    SESSION_RESUME,
)


def topic_folds(
    topics: list[str], *, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique = sorted(set(topics))
    rng = np.random.Generator(np.random.PCG64(seed))
    order = rng.permutation(len(unique))
    shuffled = [unique[i] for i in order]
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for i, topic in enumerate(shuffled):
        folds[i % n_folds].append(topic)
    topic_array = np.asarray(topics)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for held in folds:
        held_set = set(held)
        test_mask = np.array([topic in held_set for topic in topic_array])
        train_mask = ~test_mask
        out.append((np.flatnonzero(train_mask), np.flatnonzero(test_mask)))
    return out


def _subset_labels(
    categories: np.ndarray,
    *,
    positive: str,
    negatives: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isin(categories, (positive, *negatives))
    labels = (categories[mask] == positive).astype(int)
    return mask, labels


def select_c(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    seed: int,
) -> float:
    folds = topic_folds(topics, n_folds=N_INNER_FOLDS, seed=seed)
    best_c = LOGISTIC_C_GRID[0]
    best_score = -1.0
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
            x_train = standardize_apply(features[train_idx], mean, scale)
            x_test = standardize_apply(features[test_idx], mean, scale)
            model = fit_logistic(
                x_train,
                y_train,
                c_value=c_value,
                sample_weight=class_balance_weights(y_train),
            )
            score = auroc(y_test, logistic_scores(x_test, model))
            if score is not None:
                fold_scores.append(score)
        mean_score = float(np.mean(fold_scores)) if fold_scores else -1.0
        if mean_score > best_score + 1e-15 or (
            abs(mean_score - best_score) <= 1e-15 and c_value < best_c
        ):
            best_score = mean_score
            best_c = c_value
    return float(best_c)


def nested_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    seed: int,
    texts: list[str] | None = None,
    lexical: str | None = None,
    keep_models: bool = False,
) -> dict[str, Any]:
    folds = topic_folds(topics, n_folds=N_OUTER_FOLDS, seed=seed)
    oof_scores = np.full(labels.shape[0], np.nan)
    oof_proba = np.full(labels.shape[0], np.nan)
    selected: list[float] = []
    fold_models: list[dict[str, Any]] = []
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        train_topics = [topics[i] for i in train_idx]
        vocab_size = None
        if lexical is None:
            x_train_raw = features[train_idx]
            x_test_raw = features[test_idx]
        else:
            assert texts is not None
            train_texts = [texts[i] for i in train_idx]
            test_texts = [texts[i] for i in test_idx]
            vocab = fit_vocabulary(train_texts)
            vocab_size = len(vocab)
            if lexical == "bag_of_words":
                x_train_raw = transform_bow(train_texts, vocab)
                x_test_raw = transform_bow(test_texts, vocab)
            elif lexical == "tfidf":
                x_train_raw, idf = transform_tfidf(train_texts, vocab)
                x_test_raw, _ = transform_tfidf(test_texts, vocab, idf=idf)
            else:
                raise ValueError(f"unknown lexical baseline {lexical}")
        c_value = select_c(
            x_train_raw,
            labels[train_idx],
            train_topics,
            seed=seed + 17 * (fold_i + 1),
        )
        selected.append(c_value)
        mean, scale = standardize_fit(x_train_raw)
        x_train = standardize_apply(x_train_raw, mean, scale)
        x_test = standardize_apply(x_test_raw, mean, scale)
        model = fit_logistic(
            x_train,
            labels[train_idx],
            c_value=c_value,
            sample_weight=class_balance_weights(labels[train_idx]),
        )
        oof_scores[test_idx] = logistic_scores(x_test, model)
        oof_proba[test_idx] = logistic_proba(x_test, model)
        record: dict[str, Any] = {
            "fold": fold_i,
            "c_value": c_value,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
        }
        if keep_models:
            record["intercept"] = model["intercept"]
            record["coef"] = model["coef"]
            record["standardize_mean"] = mean.tolist()
            record["standardize_scale"] = scale.tolist()
            record["method"] = model["method"]
        if vocab_size is not None:
            record["vocab_size"] = vocab_size
        fold_models.append(record)
    score = auroc(labels, oof_scores)
    return {
        "oof_scores": oof_scores,
        "oof_proba": oof_proba,
        "auroc": score,
        "accuracy": accuracy(labels, oof_proba),
        "selected_c": selected,
        "modal_c": float(max(set(selected), key=selected.count)),
        "fold_models": fold_models,
    }


def nested_direction(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    seed: int,
) -> dict[str, Any]:
    folds = topic_folds(topics, n_folds=N_OUTER_FOLDS, seed=seed)
    oof_proj = np.full(labels.shape[0], np.nan)
    directions: list[np.ndarray] = []
    for train_idx, test_idx in folds:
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


def permute_within_topic(
    labels: np.ndarray, topics: list[str], rng: np.random.Generator
) -> np.ndarray:
    out = labels.copy()
    topic_array = np.asarray(topics)
    for topic in sorted(set(topics)):
        idx = np.flatnonzero(topic_array == topic)
        out[idx] = rng.permutation(out[idx])
    return out


def permutation_pvalue(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    observed: float,
    c_value: float,
    seed: int = PERMUTATION_SEED,
    n_permutations: int = N_PERMUTATIONS,
) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    folds = topic_folds(topics, n_folds=N_OUTER_FOLDS, seed=ANALYSIS_SEED)
    null_scores: list[float] = []
    for _ in range(n_permutations):
        perm = permute_within_topic(labels, topics, rng)
        oof = np.full(labels.shape[0], np.nan)
        for train_idx, test_idx in folds:
            mean, scale = standardize_fit(features[train_idx])
            model = fit_logistic(
                standardize_apply(features[train_idx], mean, scale),
                perm[train_idx],
                c_value=c_value,
                sample_weight=class_balance_weights(perm[train_idx]),
            )
            oof[test_idx] = logistic_scores(
                standardize_apply(features[test_idx], mean, scale), model
            )
        value = auroc(perm, oof)
        if value is not None:
            null_scores.append(value)
    arr = np.asarray(null_scores, dtype=float)
    n_ge = int(np.sum(arr >= observed - 1e-15))
    p_value = (1.0 + n_ge) / (1.0 + float(arr.size))
    return {
        "n_permutations": int(arr.size),
        "p_value": float(p_value),
        "null_mean": float(arr.mean()) if arr.size else None,
        "null_p95": float(np.quantile(arr, 0.95)) if arr.size else None,
        "c_value": float(c_value),
        "seed": seed,
        "scheme": "within_topic_label_permutation",
        "c_rule": "modal_inner_selected_c_from_unpermuted_probe",
    }


def direction_permutation_pvalue(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    *,
    observed: float,
    seed: int,
    n_permutations: int = N_PERMUTATIONS,
) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    folds = topic_folds(topics, n_folds=N_OUTER_FOLDS, seed=ANALYSIS_SEED)
    null_scores: list[float] = []
    for _ in range(n_permutations):
        perm = permute_within_topic(labels, topics, rng)
        oof = np.full(labels.shape[0], np.nan)
        for train_idx, test_idx in folds:
            direction = unit_difference_of_means(
                features[train_idx], perm[train_idx]
            )
            oof[test_idx] = projections(features[test_idx], direction)
        value = auroc(perm, oof)
        if value is not None:
            null_scores.append(value)
    arr = np.asarray(null_scores, dtype=float)
    n_ge = int(np.sum(arr >= observed - 1e-15))
    p_value = (1.0 + n_ge) / (1.0 + float(arr.size))
    return {
        "n_permutations": int(arr.size),
        "p_value": float(p_value),
        "null_mean": float(arr.mean()) if arr.size else None,
        "null_p95": float(np.quantile(arr, 0.95)) if arr.size else None,
        "seed": seed,
        "scheme": "within_topic_label_permutation",
    }


def residualize_oof_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    covariates: np.ndarray,
    topics: list[str],
    missing: np.ndarray | None,
    *,
    seed: int,
) -> dict[str, Any]:
    folds = topic_folds(topics, n_folds=N_OUTER_FOLDS, seed=seed)
    residual = np.full(labels.shape[0], np.nan)
    n_missing = 0 if missing is None else int(missing.sum())
    for train_idx, test_idx in folds:
        train_keep = train_idx
        test_keep = test_idx
        if missing is not None:
            train_keep = train_idx[~missing[train_idx]]
            test_keep = test_idx[~missing[test_idx]]
        finite_train = np.isfinite(scores[train_keep])
        finite_test = np.isfinite(scores[test_keep])
        train_keep = train_keep[finite_train]
        test_keep = test_keep[finite_test]
        if train_keep.size <= covariates.shape[1] + 1:
            continue
        partitions = ["discovery"] * int(train_keep.size)
        fit = residualize_discovery_only(
            scores[train_keep], covariates[train_keep], partitions
        )
        residual[test_keep] = apply_ols(
            scores[test_keep], covariates[test_keep], fit
        )
    return {
        "oof_residuals": residual,
        "auroc": auroc(labels[np.isfinite(residual)], residual[np.isfinite(residual)]),
        "n_vad_missing": n_missing,
        "imputed": False,
    }


def natural_ranges(
    projection_values: np.ndarray, categories: np.ndarray
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for category in sorted(set(categories.tolist())):
        vals = projection_values[categories == category]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        out[str(category)] = {
            "n": int(vals.size),
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "percentiles": {
                str(p): float(np.percentile(vals, p))
                for p in NATURAL_RANGE_PERCENTILES
            },
        }
    return out


def session_contingency(
    categories: np.ndarray, sessions: np.ndarray
) -> dict[str, Any]:
    table: dict[str, dict[str, int]] = {}
    for category in sorted(set(categories.tolist())):
        table[str(category)] = {
            SESSION_RECOVERED: int(
                np.sum((categories == category) & (sessions == SESSION_RECOVERED))
            ),
            SESSION_RESUME: int(
                np.sum((categories == category) & (sessions == SESSION_RESUME))
            ),
        }
    both = [
        category
        for category, counts in table.items()
        if counts[SESSION_RECOVERED] > 0 and counts[SESSION_RESUME] > 0
    ]
    return {
        "counts": table,
        "categories_in_both_sessions": both,
        "primary_constructs_identifiable_from_session": False,
        "note": (
            "Desperation is entirely recovered. Relaxation and primary-neutral "
            "are entirely resume-extracted. Frustration is the only affective "
            "category present in both sessions."
        ),
    }


def session_confound(
    features: np.ndarray,
    sessions: np.ndarray,
    topics: list[str],
    categories: np.ndarray,
    *,
    seed: int,
) -> dict[str, Any]:
    labels = (sessions == SESSION_RESUME).astype(int)
    if len(set(labels.tolist())) < 2:
        return {"ok": False, "reason": "single_session"}
    nested = nested_logistic(features, labels, topics, seed=seed)
    recovered = features[sessions == SESSION_RECOVERED]
    resume = features[sessions == SESSION_RESUME]
    mean_shift = float(
        np.linalg.norm(resume.mean(axis=0) - recovered.mean(axis=0))
    )
    within: dict[str, Any] = {}
    for category in SESSION_BOTH_CATEGORIES:
        mask = categories == category
        if int(mask.sum()) == 0:
            continue
        cat_sessions = sessions[mask]
        if len(set(cat_sessions.tolist())) < 2:
            within[category] = {"ok": False, "reason": "single_session"}
            continue
        cat_labels = (cat_sessions == SESSION_RESUME).astype(int)
        cat_topics = [topics[i] for i in np.flatnonzero(mask)]
        cat_nested = nested_logistic(
            features[mask], cat_labels, cat_topics, seed=seed + 11
        )
        within[category] = {
            "ok": True,
            "n": int(mask.sum()),
            "n_resume": int(cat_labels.sum()),
            "session_probe_auroc": cat_nested["auroc"],
            "session_probe_accuracy": cat_nested["accuracy"],
        }
    return {
        "ok": True,
        "n_recovered": int((sessions == SESSION_RECOVERED).sum()),
        "n_resume": int((sessions == SESSION_RESUME).sum()),
        "session_probe_auroc": nested["auroc"],
        "session_probe_accuracy": nested["accuracy"],
        "mean_activation_shift_l2": mean_shift,
        "category_session_contingency": session_contingency(categories, sessions),
        "within_category": within,
        "note": (
            "Session labels mark T010-B recovered primary records versus "
            "T010-B-R1 newly extracted records. All-primary session AUROC is "
            "category-confounded."
        ),
    }


def feasibility_statement(probe: dict[str, Any]) -> dict[str, Any]:
    auroc_value = probe.get("auroc")
    p_value = (probe.get("permutation") or {}).get("p_value")
    ci_low = (probe.get("bootstrap") or {}).get("ci95_low")
    present = bool(
        auroc_value is not None
        and p_value is not None
        and ci_low is not None
        and p_value <= REPORTING_ALPHA
        and ci_low > CHANCE_AUROC
    )
    return {
        "end_of_core_iteration": END_OF_CORE_ITERATION,
        "held_out_topic_decodability_reported_present": present,
        "alpha": REPORTING_ALPHA,
        "chance_auroc": CHANCE_AUROC,
        "probe_auroc": auroc_value,
        "permutation_p": p_value,
        "ci95_low": ci_low,
        "threshold_modified_after_results": False,
    }


def _lexical_block(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "auroc": result["auroc"],
        "accuracy": result["accuracy"],
        "selected_c": result["selected_c"],
        "modal_c": result["modal_c"],
        "iteration_invariant": True,
        "oof_scores": result["oof_scores"].tolist(),
        "fold_models": result["fold_models"],
    }


def _contrast_bundle(
    *,
    name: str,
    features_by_iter: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    records: list[dict[str, Any]],
    seed: int,
    run_permutation: bool,
) -> dict[str, Any]:
    print(f"T011 contrast {name}: lexical/style baselines", flush=True)
    vad_values, vad_missing = vad_matrix(records)
    style = stylistic_matrix(records)
    bow = nested_logistic(
        np.zeros((labels.shape[0], 1)),
        labels,
        topics,
        seed=seed + 100,
        texts=texts,
        lexical="bag_of_words",
    )
    tfidf = nested_logistic(
        np.zeros((labels.shape[0], 1)),
        labels,
        topics,
        seed=seed + 200,
        texts=texts,
        lexical="tfidf",
    )
    style_probe = nested_logistic(style, labels, topics, seed=seed + 300)
    iterations: dict[str, Any] = {}
    for iteration in range(N_RECURRENCES):
        print(f"T011 contrast {name}: iteration {iteration}", flush=True)
        features = features_by_iter[:, iteration, :]
        probe = nested_logistic(
            features, labels, topics, seed=seed + iteration, keep_models=True
        )
        direction = nested_direction(
            features, labels, topics, seed=seed + iteration
        )
        probe["bootstrap"] = clustered_bootstrap_auroc(
            labels, probe["oof_scores"], topics, seed=BOOTSTRAP_SEED + iteration
        )
        direction["bootstrap"] = clustered_bootstrap_auroc(
            labels,
            direction["oof_projections"],
            topics,
            seed=BOOTSTRAP_SEED + 50 + iteration,
        )
        if run_permutation:
            probe["permutation"] = permutation_pvalue(
                features,
                labels,
                topics,
                observed=float(probe["auroc"] or 0.0),
                c_value=float(probe["modal_c"]),
                seed=PERMUTATION_SEED + iteration,
            )
            direction["permutation"] = direction_permutation_pvalue(
                features,
                labels,
                topics,
                observed=float(direction["auroc"] or 0.0),
                seed=PERMUTATION_SEED + 50 + iteration,
            )
        vad_dir = residualize_oof_scores(
            direction["oof_projections"],
            labels,
            vad_values,
            topics,
            vad_missing,
            seed=seed + iteration,
        )
        style_dir = residualize_oof_scores(
            direction["oof_projections"],
            labels,
            style,
            topics,
            None,
            seed=seed + iteration,
        )
        lexical_scores = tfidf["oof_scores"].reshape(-1, 1)
        lex_dir = residualize_oof_scores(
            direction["oof_projections"],
            labels,
            lexical_scores,
            topics,
            ~np.isfinite(tfidf["oof_scores"]),
            seed=seed + iteration,
        )
        vad_probe = residualize_oof_scores(
            probe["oof_scores"],
            labels,
            vad_values,
            topics,
            vad_missing,
            seed=seed + iteration,
        )
        style_probe_resid = residualize_oof_scores(
            probe["oof_scores"],
            labels,
            style,
            topics,
            None,
            seed=seed + iteration,
        )
        lex_probe = residualize_oof_scores(
            probe["oof_scores"],
            labels,
            lexical_scores,
            topics,
            ~np.isfinite(tfidf["oof_scores"]),
            seed=seed + iteration,
        )
        residual_items = (
            vad_dir,
            style_dir,
            lex_dir,
            vad_probe,
            style_probe_resid,
            lex_probe,
        )
        for item in residual_items:
            item["bootstrap"] = clustered_bootstrap_auroc(
                labels,
                item["oof_residuals"],
                topics,
                seed=BOOTSTRAP_SEED + 100 + iteration,
            )
        iterations[str(iteration)] = {
            "probe": {
                "auroc": probe["auroc"],
                "accuracy": probe["accuracy"],
                "selected_c": probe["selected_c"],
                "modal_c": probe["modal_c"],
                "bootstrap": probe["bootstrap"],
                "permutation": probe.get("permutation"),
                "oof_scores": probe["oof_scores"].tolist(),
                "oof_proba": probe["oof_proba"].tolist(),
                "fold_models": probe["fold_models"],
            },
            "direction": {
                "auroc": direction["auroc"],
                "bootstrap": direction["bootstrap"],
                "permutation": direction.get("permutation"),
                "mean_pairwise_cosine": direction["mean_pairwise_cosine"],
                "mean_cosine_to_full": direction["mean_cosine_to_full"],
                "min_pairwise_cosine": direction["min_pairwise_cosine"],
                "full_direction": direction["full_direction"].tolist(),
                "fold_directions": [d.tolist() for d in direction["directions"]],
                "oof_projections": direction["oof_projections"].tolist(),
                "natural_ranges": natural_ranges(
                    direction["oof_projections"],
                    np.array([rec["research_category"] for rec in records]),
                ),
            },
            "lexical_bow": _lexical_block(bow),
            "lexical_tfidf": _lexical_block(tfidf),
            "style_length": {
                "auroc": style_probe["auroc"],
                "accuracy": style_probe["accuracy"],
                "modal_c": style_probe["modal_c"],
                "iteration_invariant": True,
            },
            "residualized": {
                "direction": {
                    "vad": {
                        "auroc": vad_dir["auroc"],
                        "n_vad_missing": vad_dir["n_vad_missing"],
                        "bootstrap": vad_dir["bootstrap"],
                        "oof_residuals": vad_dir["oof_residuals"].tolist(),
                    },
                    "style_length": {
                        "auroc": style_dir["auroc"],
                        "bootstrap": style_dir["bootstrap"],
                        "oof_residuals": style_dir["oof_residuals"].tolist(),
                    },
                    "tfidf_score": {
                        "auroc": lex_dir["auroc"],
                        "bootstrap": lex_dir["bootstrap"],
                        "oof_residuals": lex_dir["oof_residuals"].tolist(),
                    },
                },
                "probe": {
                    "vad": {
                        "auroc": vad_probe["auroc"],
                        "n_vad_missing": vad_probe["n_vad_missing"],
                        "bootstrap": vad_probe["bootstrap"],
                        "oof_residuals": vad_probe["oof_residuals"].tolist(),
                    },
                    "style_length": {
                        "auroc": style_probe_resid["auroc"],
                        "bootstrap": style_probe_resid["bootstrap"],
                        "oof_residuals": style_probe_resid["oof_residuals"].tolist(),
                    },
                    "tfidf_score": {
                        "auroc": lex_probe["auroc"],
                        "bootstrap": lex_probe["bootstrap"],
                        "oof_residuals": lex_probe["oof_residuals"].tolist(),
                    },
                },
            },
        }
    end = iterations[str(END_OF_CORE_ITERATION)]
    return {
        "name": name,
        "n": int(labels.shape[0]),
        "n_positive": int(labels.sum()),
        "category_counts": dict(Counter(rec["research_category"] for rec in records)),
        "n_vad_missing": int(vad_missing.sum()),
        "iterations": iterations,
        "end_of_core_feasibility": feasibility_statement(end["probe"]),
        "probe_exceeds_tfidf_end_of_core": bool(
            (end["probe"]["auroc"] or 0) > (end["lexical_tfidf"]["auroc"] or 0)
        ),
        "probe_exceeds_bow_end_of_core": bool(
            (end["probe"]["auroc"] or 0) > (end["lexical_bow"]["auroc"] or 0)
        ),
    }


def run_analysis(dataset: dict[str, Any]) -> dict[str, Any]:
    records = dataset["primary_records"]
    activations = dataset["primary_activations"]
    categories = np.asarray([row["research_category"] for row in records])
    topics = [row["topic"] for row in records]
    texts = [row["text"] for row in records]
    sessions = np.asarray([row["session"] for row in records])
    results: dict[str, Any] = {
        "primary": {},
        "exploratory": {},
        "discriminants": {},
        "neutral_controls": {},
        "session": {},
        "denoising": {},
    }
    other_affect = {
        construct: tuple(cat for cat in AFFECTIVE_CATEGORIES if cat != construct)
        for construct in (*PRIMARY_CONSTRUCTS, *EXPLORATORY_CONSTRUCTS)
    }
    for i, construct in enumerate(PRIMARY_CONSTRUCTS):
        mask, labels = _subset_labels(
            categories, positive=construct, negatives=other_affect[construct]
        )
        subset_records = [records[j] for j in np.flatnonzero(mask)]
        results["primary"][construct] = _contrast_bundle(
            name=f"{construct}_versus_other_affect",
            features_by_iter=activations[mask],
            labels=labels,
            topics=[topics[j] for j in np.flatnonzero(mask)],
            texts=[texts[j] for j in np.flatnonzero(mask)],
            records=subset_records,
            seed=ANALYSIS_SEED + 1000 * (i + 1),
            run_permutation=True,
        )
    for i, construct in enumerate(EXPLORATORY_CONSTRUCTS):
        mask, labels = _subset_labels(
            categories, positive=construct, negatives=other_affect[construct]
        )
        subset_records = [records[j] for j in np.flatnonzero(mask)]
        results["exploratory"][construct] = _contrast_bundle(
            name=f"{construct}_versus_other_affect",
            features_by_iter=activations[mask],
            labels=labels,
            topics=[topics[j] for j in np.flatnonzero(mask)],
            texts=[texts[j] for j in np.flatnonzero(mask)],
            records=subset_records,
            seed=ANALYSIS_SEED + 4000 + 1000 * i,
            run_permutation=True,
        )
    for i, (positive, negative) in enumerate(RELATED_DISCRIMINANT_PAIRS):
        mask, labels = _subset_labels(
            categories, positive=positive, negatives=(negative,)
        )
        subset_records = [records[j] for j in np.flatnonzero(mask)]
        results["discriminants"][f"{positive}_versus_{negative}"] = _contrast_bundle(
            name=f"{positive}_versus_{negative}",
            features_by_iter=activations[mask],
            labels=labels,
            topics=[topics[j] for j in np.flatnonzero(mask)],
            texts=[texts[j] for j in np.flatnonzero(mask)],
            records=subset_records,
            seed=ANALYSIS_SEED + 8000 + 100 * i,
            run_permutation=positive in PRIMARY_CONSTRUCTS
            and negative == "calmness",
        )
    for i, construct in enumerate(PRIMARY_CONSTRUCTS):
        mask, labels = _subset_labels(
            categories,
            positive=construct,
            negatives=(PRIMARY_NEUTRAL_CATEGORY,),
        )
        subset_records = [records[j] for j in np.flatnonzero(mask)]
        results["neutral_controls"][f"{construct}_versus_primary_neutral"] = (
            _contrast_bundle(
                name=f"{construct}_versus_primary_neutral",
                features_by_iter=activations[mask],
                labels=labels,
                topics=[topics[j] for j in np.flatnonzero(mask)],
                texts=[texts[j] for j in np.flatnonzero(mask)],
                records=subset_records,
                seed=ANALYSIS_SEED + 12000 + 100 * i,
                run_permutation=False,
            )
        )
    print("T011 session provenance", flush=True)
    results["session"]["end_of_core"] = session_confound(
        activations[:, END_OF_CORE_ITERATION, :],
        sessions,
        topics,
        categories,
        seed=ANALYSIS_SEED + 15000,
    )
    denoising_proj: dict[str, Any] = {}
    for construct in PRIMARY_CONSTRUCTS:
        by_iter: dict[str, Any] = {}
        for iteration in range(N_RECURRENCES):
            direction = np.asarray(
                results["primary"][construct]["iterations"][str(iteration)][
                    "direction"
                ]["full_direction"],
                dtype=float,
            )
            values = projections(
                dataset["denoising_activations"][:, iteration, :],
                direction,
            )
            by_iter[str(iteration)] = {
                "n": int(values.size),
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "percentiles": {
                    str(p): float(np.percentile(values, p))
                    for p in NATURAL_RANGE_PERCENTILES
                },
                "projections": values.tolist(),
            }
        denoising_proj[construct] = {
            "iterations": by_iter,
            "mixed_into_primary_auroc": False,
        }
    results["denoising"] = denoising_proj
    cosines: dict[str, float] = {}
    for iteration in range(N_RECURRENCES):
        d_desp = np.asarray(
            results["primary"]["desperation"]["iterations"][str(iteration)][
                "direction"
            ]["full_direction"]
        )
        d_relax = np.asarray(
            results["primary"]["relaxation"]["iterations"][str(iteration)][
                "direction"
            ]["full_direction"]
        )
        cosines[str(iteration)] = cosine(d_desp, d_relax)
    results["primary_direction_cosine_by_iteration"] = cosines
    results["primary_direction_cosine_end_of_core"] = cosines[
        str(END_OF_CORE_ITERATION)
    ]
    return results
