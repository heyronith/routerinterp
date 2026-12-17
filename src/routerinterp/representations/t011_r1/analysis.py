"""Corrected nested T011-R1 analysis for priority contrasts."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.representations.spec import N_RECURRENCES
from routerinterp.representations.t011.analysis import (
    feasibility_statement,
    natural_ranges,
)
from routerinterp.representations.t011.spec import AFFECTIVE_CATEGORIES
from routerinterp.representations.t011_r1.checkpoints import (
    iteration_checkpoint_path,
    progress_path,
    stop_flag_path,
    verify_iteration_checkpoint,
)
from routerinterp.representations.t011_r1.lexical import stylistic_matrix, vad_matrix
from routerinterp.representations.t011_r1.linear import (
    class_balance_weights,
    cosine,
    fit_logistic,
    projections,
    standardize_apply,
    standardize_fit,
)
from routerinterp.representations.t011_r1.nested import (
    CheckpointBoundaryStop,
    clustered_bootstrap_auroc,
    nested_direction,
    nested_logistic,
    paired_bootstrap_auroc_difference,
    permutation_pvalues,
    select_c_activation,
    shared_outer_folds,
)
from routerinterp.representations.t011_r1.residual import nested_crossfit_residualize
from routerinterp.representations.t011_r1.spec import (
    AWAITING,
    BOOTSTRAP_SEED,
    END_OF_CORE_ITERATION,
    N_WORKERS,
    OUTER_FOLD_SEED,
    PERMUTATION_SEED,
    PRIORITY_DISCRIMINANT,
    PRIORITY_PRIMARY,
)


def _subset_labels(
    categories: np.ndarray,
    *,
    positive: str,
    negatives: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isin(categories, (positive, *negatives))
    labels = (categories[mask] == positive).astype(int)
    return mask, labels


def fit_full_discovery_probe(
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
) -> dict[str, Any]:
    c_value, diag = select_c_activation(
        features, labels, topics, seed=OUTER_FOLD_SEED
    )
    mean, scale = standardize_fit(features)
    model = fit_logistic(
        standardize_apply(features, mean, scale),
        labels,
        c_value=c_value,
        sample_weight=class_balance_weights(labels),
    )
    return {
        "c_value": c_value,
        "intercept": model["intercept"],
        "coef": model["coef"],
        "standardize_mean": mean.tolist(),
        "standardize_scale": scale.tolist(),
        "method": model["method"],
        "converged": model["converged"],
        "n_iter": model["n_iter"],
        "max_abs_step": model["max_abs_step"],
        "n": int(labels.shape[0]),
        "discovery_only": True,
        "used_for_held_out_evaluation": False,
        "solver_inner": {
            "n_fits": len(diag),
            "n_converged": int(sum(1 for row in diag if row["converged"])),
        },
    }


def _checkpoint_path(root: Path, name: str, iteration: int) -> Path:
    return iteration_checkpoint_path(root, name, iteration)


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    from routerinterp.representations.t011_r1.checkpoints import atomic_write_json

    atomic_write_json(path, payload)


def _lexical_block(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "auroc": result["auroc"],
        "accuracy": result["accuracy"],
        "selected_c": result["selected_c"],
        "modal_c": result["modal_c"],
        "iteration_invariant": True,
        "solver": result["solver"],
        "outer_fold_seed": result["outer_fold_seed"],
        "oof_scores": result["oof_scores"].tolist(),
        "fold_models": result["fold_models"],
    }


def run_priority_contrast(
    *,
    name: str,
    features_by_iter: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    records: list[dict[str, Any]],
    checkpoint_root: Path,
    n_workers: int = N_WORKERS,
    profile: dict[str, Any],
    batch_runner: Any | None = None,
    safeguard_check: Any | None = None,
) -> dict[str, Any]:
    # Fast path: all iteration checkpoints present → skip recomputation.
    preloaded: dict[str, Any] = {}
    all_present = True
    for iteration in range(N_RECURRENCES):
        ckpt = _checkpoint_path(checkpoint_root, name, iteration)
        if not ckpt.is_file():
            all_present = False
            break
        verify_iteration_checkpoint(ckpt)
        preloaded[str(iteration)] = json.loads(ckpt.read_text())
    if all_present:
        print(f"T011-R1 {name}: resume all iterations from checkpoints", flush=True)
        if safeguard_check is not None:
            safeguard_check(f"{name}.fully_resumed")
        end = preloaded[str(END_OF_CORE_ITERATION)]
        return {
            "name": name,
            "status": "corrected",
            "n": int(labels.shape[0]),
            "n_positive": int(labels.sum()),
            "category_counts": dict(
                Counter(rec["research_category"] for rec in records)
            ),
            "n_vad_missing": int(vad_matrix(records)[1].sum()),
            "shared_outer_folds": True,
            "outer_fold_seed": OUTER_FOLD_SEED,
            "iterations": preloaded,
            "end_of_core_feasibility": feasibility_statement(end["probe"]),
            "probe_exceeds_tfidf_end_of_core": bool(
                (end["probe"]["auroc"] or 0) > (end["lexical_tfidf"]["auroc"] or 0)
            ),
            "probe_exceeds_bow_end_of_core": bool(
                (end["probe"]["auroc"] or 0) > (end["lexical_bow"]["auroc"] or 0)
            ),
            "fully_resumed_from_checkpoints": True,
        }
    folds = shared_outer_folds(topics)
    vad_values, vad_missing = vad_matrix(records)
    style = stylistic_matrix(records)
    if safeguard_check is not None:
        safeguard_check(f"{name}.start")
    t0 = time.perf_counter()
    print(f"T011-R1 {name}: lexical/style baselines", flush=True)
    bow = nested_logistic(
        labels, topics, texts=texts, lexical="bag_of_words", folds=folds
    )
    tfidf = nested_logistic(
        labels, topics, texts=texts, lexical="tfidf", folds=folds
    )
    style_probe = nested_logistic(labels, topics, features=style, folds=folds)
    profile[f"{name}.lexical_style_seconds"] = time.perf_counter() - t0
    iterations: dict[str, Any] = {}
    for iteration in range(N_RECURRENCES):
        if safeguard_check is not None:
            safeguard_check(f"{name}.iteration_{iteration}.enter")
        ckpt = _checkpoint_path(checkpoint_root, name, iteration)
        if ckpt.is_file():
            print(f"T011-R1 {name}: resume iteration {iteration}", flush=True)
            verify_iteration_checkpoint(ckpt)
            iterations[str(iteration)] = json.loads(ckpt.read_text())
            if stop_flag_path(checkpoint_root).is_file():
                raise CheckpointBoundaryStop(
                    f"stop at complete checkpoint {name} iteration {iteration}"
                )
            continue
        print(
            f"T011-R1 {name}: iteration {iteration}/{N_RECURRENCES - 1}",
            flush=True,
        )
        t_iter = time.perf_counter()
        features = features_by_iter[:, iteration, :]
        probe = nested_logistic(
            labels,
            topics,
            features=features,
            folds=folds,
            keep_models=True,
        )
        direction = nested_direction(features, labels, topics, folds=folds)
        probe_boot = clustered_bootstrap_auroc(
            labels,
            probe["oof_scores"],
            topics,
            seed=BOOTSTRAP_SEED + iteration,
        )
        direction_boot = clustered_bootstrap_auroc(
            labels,
            direction["oof_projections"],
            topics,
            seed=BOOTSTRAP_SEED + 50 + iteration,
        )
        paired = {
            "probe_minus_tfidf": paired_bootstrap_auroc_difference(
                labels,
                probe["oof_scores"],
                tfidf["oof_scores"],
                topics,
                seed=BOOTSTRAP_SEED + 200 + iteration,
            ),
            "probe_minus_bow": paired_bootstrap_auroc_difference(
                labels,
                probe["oof_scores"],
                bow["oof_scores"],
                topics,
                seed=BOOTSTRAP_SEED + 300 + iteration,
            ),
        }
        t_perm = time.perf_counter()
        perm = permutation_pvalues(
            features,
            labels,
            topics,
            observed_probe=float(probe["auroc"] or 0.0),
            observed_direction=float(direction["auroc"] or 0.0),
            seed=PERMUTATION_SEED + 1000 * iteration,
            n_workers=n_workers,
            progress_prefix=f"T011-R1 {name} iter {iteration}",
            checkpoint_root=checkpoint_root,
            contrast_name=name,
            iteration=iteration,
            stop_path=stop_flag_path(checkpoint_root),
            progress_file=progress_path(checkpoint_root, name, iteration),
            batch_runner=batch_runner,
        )
        profile[f"{name}.iteration_{iteration}.permutation_seconds"] = (
            time.perf_counter() - t_perm
        )
        t_resid = time.perf_counter()
        resid = nested_crossfit_residualize(
            labels=labels,
            topics=topics,
            texts=texts,
            probe_oof=probe["oof_scores"],
            direction_oof=direction["oof_projections"],
            features=features,
            vad=vad_values,
            vad_missing=vad_missing,
            style=style,
            tfidf_oof=tfidf["oof_scores"],
        )
        profile[f"{name}.iteration_{iteration}.residual_seconds"] = (
            time.perf_counter() - t_resid
        )
        full_probe = fit_full_discovery_probe(features, labels, topics)
        item = {
            "probe": {
                "auroc": probe["auroc"],
                "accuracy": probe["accuracy"],
                "selected_c": probe["selected_c"],
                "modal_c": probe["modal_c"],
                "bootstrap": probe_boot,
                "permutation": perm["probe"],
                "solver": probe["solver"],
                "outer_fold_seed": probe["outer_fold_seed"],
                "oof_scores": probe["oof_scores"].tolist(),
                "oof_proba": probe["oof_proba"].tolist(),
                "fold_models": probe["fold_models"],
                "full_discovery_probe": full_probe,
            },
            "direction": {
                "auroc": direction["auroc"],
                "bootstrap": direction_boot,
                "permutation": perm["direction"],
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
                "outer_fold_seed": direction["outer_fold_seed"],
            },
            "lexical_bow": _lexical_block(bow),
            "lexical_tfidf": _lexical_block(tfidf),
            "style_length": {
                "auroc": style_probe["auroc"],
                "accuracy": style_probe["accuracy"],
                "modal_c": style_probe["modal_c"],
                "solver": style_probe["solver"],
                "iteration_invariant": True,
                "outer_fold_seed": style_probe["outer_fold_seed"],
            },
            "paired_auroc_difference": paired,
            "residualized": {
                "probe": {
                    key: {
                        "auroc": resid["probe"][key]["auroc"],
                        "oof_residuals": resid["probe"][key][
                            "oof_residuals"
                        ].tolist(),
                        "bootstrap": clustered_bootstrap_auroc(
                            labels,
                            resid["probe"][key]["oof_residuals"],
                            topics,
                            seed=BOOTSTRAP_SEED + 100 + iteration,
                        ),
                    }
                    for key in ("vad", "style_length", "tfidf_score")
                },
                "direction": {
                    key: {
                        "auroc": resid["direction"][key]["auroc"],
                        "oof_residuals": resid["direction"][key][
                            "oof_residuals"
                        ].tolist(),
                        "bootstrap": clustered_bootstrap_auroc(
                            labels,
                            resid["direction"][key]["oof_residuals"],
                            topics,
                            seed=BOOTSTRAP_SEED + 150 + iteration,
                        ),
                    }
                    for key in ("vad", "style_length", "tfidf_score")
                },
                "n_vad_missing": resid["n_vad_missing"],
                "cross_fitted": True,
                "fold_fits": resid["fold_fits"],
            },
        }
        _write_checkpoint(ckpt, item)
        verify_iteration_checkpoint(ckpt)
        iterations[str(iteration)] = item
        profile[f"{name}.iteration_{iteration}.seconds"] = (
            time.perf_counter() - t_iter
        )
        if safeguard_check is not None:
            safeguard_check(f"{name}.iteration_{iteration}.complete")
        if stop_flag_path(checkpoint_root).is_file():
            raise CheckpointBoundaryStop(
                f"stop at complete checkpoint {name} iteration {iteration}"
            )
    end = iterations[str(END_OF_CORE_ITERATION)]
    return {
        "name": name,
        "status": "corrected",
        "n": int(labels.shape[0]),
        "n_positive": int(labels.sum()),
        "category_counts": dict(Counter(rec["research_category"] for rec in records)),
        "n_vad_missing": int(vad_missing.sum()),
        "shared_outer_folds": True,
        "outer_fold_seed": OUTER_FOLD_SEED,
        "iterations": iterations,
        "end_of_core_feasibility": feasibility_statement(end["probe"]),
        "probe_exceeds_tfidf_end_of_core": bool(
            (end["probe"]["auroc"] or 0) > (end["lexical_tfidf"]["auroc"] or 0)
        ),
        "probe_exceeds_bow_end_of_core": bool(
            (end["probe"]["auroc"] or 0) > (end["lexical_bow"]["auroc"] or 0)
        ),
    }


def awaiting_block(original: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "status": AWAITING,
        "original_t011_preserved": True,
        "original_metrics_reference": original,
    }


def run_corrected_analysis(
    dataset: dict[str, Any],
    *,
    original_results: dict[str, Any],
    checkpoint_root: Path,
    n_workers: int = N_WORKERS,
    batch_runner: Any | None = None,
    safeguard_check: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    records = dataset["primary_records"]
    activations = dataset["primary_activations"]
    categories = np.asarray([row["research_category"] for row in records])
    topics = [row["topic"] for row in records]
    texts = [row["text"] for row in records]
    profile: dict[str, Any] = {"n_workers": n_workers}
    t_all = time.perf_counter()
    results: dict[str, Any] = {
        "primary": {},
        "discriminants": {},
        "awaiting_corrected_computation": {},
    }
    other_affect = {
        construct: tuple(cat for cat in AFFECTIVE_CATEGORIES if cat != construct)
        for construct in PRIORITY_PRIMARY
    }
    for construct in PRIORITY_PRIMARY:
        mask, labels = _subset_labels(
            categories, positive=construct, negatives=other_affect[construct]
        )
        subset_records = [records[j] for j in np.flatnonzero(mask)]
        results["primary"][construct] = run_priority_contrast(
            name=f"{construct}_versus_other_affect",
            features_by_iter=activations[mask],
            labels=labels,
            topics=[topics[j] for j in np.flatnonzero(mask)],
            texts=[texts[j] for j in np.flatnonzero(mask)],
            records=subset_records,
            checkpoint_root=checkpoint_root,
            n_workers=n_workers,
            profile=profile,
            batch_runner=batch_runner,
            safeguard_check=safeguard_check,
        )
    mask, labels = _subset_labels(
        categories, positive="relaxation", negatives=("calmness",)
    )
    subset_records = [records[j] for j in np.flatnonzero(mask)]
    results["discriminants"][PRIORITY_DISCRIMINANT] = run_priority_contrast(
        name=PRIORITY_DISCRIMINANT,
        features_by_iter=activations[mask],
        labels=labels,
        topics=[topics[j] for j in np.flatnonzero(mask)],
        texts=[texts[j] for j in np.flatnonzero(mask)],
        records=subset_records,
        checkpoint_root=checkpoint_root,
        n_workers=n_workers,
        profile=profile,
        batch_runner=batch_runner,
        safeguard_check=safeguard_check,
    )
    results["awaiting_corrected_computation"] = {
        "fear": awaiting_block(original_results.get("exploratory", {}).get("fear")),
        "other_discriminants": {
            key: awaiting_block(value)
            for key, value in original_results.get("discriminants", {}).items()
            if key != PRIORITY_DISCRIMINANT
        },
        "neutral_controls": {
            key: awaiting_block(value)
            for key, value in original_results.get("neutral_controls", {}).items()
        },
        "session": awaiting_block(original_results.get("session")),
    }
    denoising_proj: dict[str, Any] = {}
    for construct in PRIORITY_PRIMARY:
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
                "projections": values.tolist(),
            }
        denoising_proj[construct] = {
            "iterations": by_iter,
            "mixed_into_primary_auroc": False,
            "status": "corrected_from_priority_directions",
        }
    results["denoising"] = denoising_proj
    cosines = {}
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
    profile["total_seconds"] = time.perf_counter() - t_all
    return results, profile
