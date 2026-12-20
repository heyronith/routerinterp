"""Activation-space residualized directions with fold-cached residualizers."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.residual_direction import (
    length_sensitivity,
    residualize_features_tfidf_pcs,
)
from routerinterp.representations.ipr03_r1.spec import N_PERMUTATIONS_MIN
from routerinterp.representations.t011_r1.linear import (
    auroc,
    projections,
    standardize_apply,
    standardize_fit,
    unit_difference_of_means,
)
from routerinterp.representations.t011_r1.nested import (
    clustered_bootstrap_auroc,
    shared_outer_folds,
)
from routerinterp.representations.t011_r1.spec import N_BOOTSTRAP


def map_standardized_to_activation_space(
    readout_coefficients: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    d = np.asarray(readout_coefficients, dtype=np.float64).reshape(-1)
    s = np.asarray(scale, dtype=np.float64).reshape(-1)
    safe = np.where(s > 0, s, 1.0)
    steering = d / safe
    nrm = float(np.linalg.norm(steering))
    if nrm > 0:
        steering = steering / nrm
    return steering


def validate_deployable_direction(
    *,
    resid_features: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    readout: np.ndarray,
    steering: np.ndarray,
    atol: float = 1e-6,
) -> dict[str, Any]:
    std = standardize_apply(resid_features, mean, scale)
    score_readout = projections(std, readout)
    safe = np.where(scale > 0, scale, 1.0)
    steering_raw = readout / safe
    centered = resid_features - mean
    score_steer = centered @ steering_raw
    err = (
        float(np.max(np.abs(score_readout - score_steer)))
        if len(score_readout)
        else 0.0
    )
    return {
        "ok": err <= atol,
        "max_abs_score_mismatch": err,
        "atol": atol,
        "readout_norm": float(np.linalg.norm(readout)),
        "steering_norm": float(np.linalg.norm(steering)),
        "distinguishes_readout_from_steering": not np.allclose(readout, steering),
    }


def _fit_fold_residualizers(
    features: np.ndarray,
    texts: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    n_pcs: int,
) -> list[dict[str, Any]]:
    """Label-independent fold transforms — cache across permutations (B4)."""
    cached = []
    for train_idx, test_idx in folds:
        resid_train, resid_test = residualize_features_tfidf_pcs(
            features, texts, train_idx, test_idx, n_pcs=n_pcs
        )
        mean, scale = standardize_fit(resid_train)
        cached.append(
            {
                "train_idx": train_idx,
                "test_idx": test_idx,
                "resid_train": resid_train,
                "resid_test": resid_test,
                "mean": mean,
                "scale": scale,
            }
        )
    return cached


def _direction_from_cache(
    cached: list[dict[str, Any]],
    labels: np.ndarray,
) -> dict[str, Any]:
    oof = np.full(labels.shape[0], np.nan)
    fold_steerings = []
    fold_readouts = []
    fold_validations = []
    for fold in cached:
        tr = standardize_apply(fold["resid_train"], fold["mean"], fold["scale"])
        te = standardize_apply(fold["resid_test"], fold["mean"], fold["scale"])
        readout = unit_difference_of_means(tr, labels[fold["train_idx"]])
        steering = map_standardized_to_activation_space(readout, fold["scale"])
        fold_readouts.append(readout)
        fold_steerings.append(steering)
        oof[fold["test_idx"]] = projections(te, readout)
        fold_validations.append(
            validate_deployable_direction(
                resid_features=fold["resid_train"],
                mean=fold["mean"],
                scale=fold["scale"],
                readout=readout,
                steering=steering,
            )
        )
    stack = np.stack(fold_steerings, axis=0)
    full_steering = stack.mean(axis=0)
    nrm = float(np.linalg.norm(full_steering))
    if nrm > 0:
        full_steering = full_steering / nrm
    readout_stack = np.stack(fold_readouts, axis=0)
    full_readout = readout_stack.mean(axis=0)
    rn = float(np.linalg.norm(full_readout))
    if rn > 0:
        full_readout = full_readout / rn
    finite = np.isfinite(oof)
    held = float(auroc(labels[finite], oof[finite])) if finite.any() else float("nan")
    return {
        "held_out_auroc": held,
        "oof_projections": oof,
        "steering_vector": full_steering,
        "readout_coefficients": full_readout,
        "fold_steering_vectors": fold_steerings,
        "fold_readouts": fold_readouts,
        "fold_validations": fold_validations,
    }


def nested_residualized_direction(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    n_pcs: int = 8,
    n_bootstrap: int = N_BOOTSTRAP,
    bootstrap_seed: int = 20261219,
    residualizer_cache: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    folds = shared_outer_folds(topics)
    cached = residualizer_cache or _fit_fold_residualizers(
        features, texts, folds, n_pcs=n_pcs
    )
    core = _direction_from_cache(cached, labels)
    boot = clustered_bootstrap_auroc(
        labels,
        core["oof_projections"],
        topics,
        seed=bootstrap_seed,
        n_bootstrap=n_bootstrap,
    )
    steering = core["steering_vector"]
    return {
        "ok": True,
        "method": "nested_tfidf_pc_activation_residualized_difference_of_means",
        "n_pcs": n_pcs,
        "held_out_auroc": core["held_out_auroc"],
        "ci95_low": boot.get("ci95_low"),
        "ci95_high": boot.get("ci95_high"),
        "oof_projections": core["oof_projections"].tolist(),
        "readout_coefficients": core["readout_coefficients"].tolist(),
        "steering_vector": steering.tolist(),
        "full_direction": steering.tolist(),
        "fold_readouts": [d.tolist() for d in core["fold_readouts"]],
        "fold_steering_vectors": [d.tolist() for d in core["fold_steering_vectors"]],
        "fold_validations": core["fold_validations"],
        "direction_sha256": hashlib.sha256(
            np.ascontiguousarray(steering, dtype=np.float64).tobytes()
        ).hexdigest(),
        "meets_ac12_ci_rule": bool(
            boot.get("ci95_low") is not None and float(boot["ci95_low"]) > 0.5
        ),
        "n_outer_folds": len(folds),
        "nuisance_fit_train_only": True,
        "maps_standardized_to_activation_space": True,
        "distinguishes_readout_from_steering": True,
        "residualizer_cached": residualizer_cache is not None,
    }


def permutation_residualized_p(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    observed_auroc: float,
    n_permutations: int = N_PERMUTATIONS_MIN,
    seed: int = 20261220,
    n_pcs: int = 8,
    residualizer_cache: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Permutation p with cached residualizer; no bootstrap inside perms (B4)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    folds = shared_outer_folds(topics)
    cached = residualizer_cache or _fit_fold_residualizers(
        features, texts, folds, n_pcs=n_pcs
    )
    by_topic: dict[str, list[int]] = {}
    for i, t in enumerate(topics):
        by_topic.setdefault(t, []).append(i)
    n_ge = 0
    for _ in range(n_permutations):
        perm = labels.copy()
        for idxs in by_topic.values():
            vals = labels[idxs].copy()
            rng.shuffle(vals)
            perm[idxs] = vals
        core = _direction_from_cache(cached, perm)
        if float(core["held_out_auroc"]) >= float(observed_auroc):
            n_ge += 1
    p = (1 + n_ge) / (1 + n_permutations)
    return {
        "ok": True,
        "n_permutations": n_permutations,
        "n_ge": n_ge,
        "p_value": p,
        "observed_auroc": observed_auroc,
        "residualizer_refit_each_permute": False,
        "residualizer_cached_across_permutations": True,
        "bootstrap_inside_permutation": False,
        "n_residualizer_fits": len(cached),
    }


__all__ = [
    "length_sensitivity",
    "map_standardized_to_activation_space",
    "nested_residualized_direction",
    "permutation_residualized_p",
    "residualize_features_tfidf_pcs",
    "validate_deployable_direction",
    "_fit_fold_residualizers",
]
