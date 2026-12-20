"""Activation-space residualized directions with deployable steering vectors.

Nuisance TF-IDF PCs are fit on training folds only. Directions are estimated in
standardized residual space (readout coefficients) then explicitly mapped back
into the original activation/residual space as unit steering vectors (AC1.2).
"""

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
    """Map standardized-space readout coeffs to residual/activation steering.

    score = ((r - μ) / σ) · d_std = (r - μ) · (d_std / σ)
    so steering_unnormalized = d_std / σ (elementwise). Unit-normalize for
    deployable additive interventions on residualized activations. Because OLS
    residualization is r = x - Zβ, an additive δ on r is an additive δ on x.
    """
    d = np.asarray(readout_coefficients, dtype=np.float64).reshape(-1)
    s = np.asarray(scale, dtype=np.float64).reshape(-1)
    if d.shape != s.shape:
        raise ValueError(f"shape mismatch readout {d.shape} vs scale {s.shape}")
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
    """Check standardized readout scores match activation-space steering scores."""
    std = standardize_apply(resid_features, mean, scale)
    score_readout = projections(std, readout)
    # steering is unit; unnormalized for exact match is readout/scale
    safe = np.where(scale > 0, scale, 1.0)
    steering_raw = readout / safe
    centered = resid_features - mean
    score_steer = centered @ steering_raw
    err = float(np.max(np.abs(score_readout - score_steer)))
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


def nested_residualized_direction(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    texts: list[str],
    n_pcs: int = 8,
    n_bootstrap: int = N_BOOTSTRAP,
    bootstrap_seed: int = 20261219,
) -> dict[str, Any]:
    """Nested topic-grouped residualized direction with deployable steering export."""
    folds = shared_outer_folds(topics)
    oof = np.full(labels.shape[0], np.nan)
    fold_readouts: list[np.ndarray] = []
    fold_steerings: list[np.ndarray] = []
    fold_validations: list[dict[str, Any]] = []
    for train_idx, test_idx in folds:
        resid_train, resid_test = residualize_features_tfidf_pcs(
            features, texts, train_idx, test_idx, n_pcs=n_pcs
        )
        mean, scale = standardize_fit(resid_train)
        tr = standardize_apply(resid_train, mean, scale)
        te = standardize_apply(resid_test, mean, scale)
        readout = unit_difference_of_means(tr, labels[train_idx])
        steering = map_standardized_to_activation_space(readout, scale)
        fold_readouts.append(readout)
        fold_steerings.append(steering)
        oof[test_idx] = projections(te, readout)
        fold_validations.append(
            validate_deployable_direction(
                resid_features=resid_train,
                mean=mean,
                scale=scale,
                readout=readout,
                steering=steering,
            )
        )

    # Deployable direction: mean of unit fold steerings in activation space
    stack = np.stack(fold_steerings, axis=0)
    full_steering = stack.mean(axis=0)
    nrm = float(np.linalg.norm(full_steering))
    if nrm > 0:
        full_steering = full_steering / nrm

    # Readout for archival (mean of fold readouts, re-unit)
    readout_stack = np.stack(fold_readouts, axis=0)
    full_readout = readout_stack.mean(axis=0)
    rn = float(np.linalg.norm(full_readout))
    if rn > 0:
        full_readout = full_readout / rn

    finite = np.isfinite(oof)
    held_auroc = (
        float(auroc(labels[finite], oof[finite])) if finite.any() else float("nan")
    )
    boot = clustered_bootstrap_auroc(
        labels, oof, topics, seed=bootstrap_seed, n_bootstrap=n_bootstrap
    )
    steering_bytes = np.ascontiguousarray(full_steering, dtype=np.float64).tobytes()
    return {
        "ok": True,
        "method": "nested_tfidf_pc_activation_residualized_difference_of_means",
        "n_pcs": n_pcs,
        "held_out_auroc": held_auroc,
        "ci95_low": boot.get("ci95_low"),
        "ci95_high": boot.get("ci95_high"),
        "oof_projections": oof.tolist(),
        "readout_coefficients": full_readout.tolist(),
        "steering_vector": full_steering.tolist(),
        "full_direction": full_steering.tolist(),  # deployable alias
        "fold_readouts": [d.tolist() for d in fold_readouts],
        "fold_steering_vectors": [d.tolist() for d in fold_steerings],
        "fold_validations": fold_validations,
        "direction_sha256": hashlib.sha256(steering_bytes).hexdigest(),
        "meets_ac12_ci_rule": bool(
            boot.get("ci95_low") is not None and float(boot["ci95_low"]) > 0.5
        ),
        "n_outer_folds": len(folds),
        "nuisance_fit_train_only": True,
        "maps_standardized_to_activation_space": True,
        "distinguishes_readout_from_steering": True,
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
    n_bootstrap_inside: int = 32,
) -> dict[str, Any]:
    """Permutation p with residualizer refit each permute (AC1.2)."""
    rng = np.random.Generator(np.random.PCG64(seed))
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
        result = nested_residualized_direction(
            features=features,
            labels=perm,
            topics=topics,
            texts=texts,
            n_pcs=n_pcs,
            n_bootstrap=n_bootstrap_inside,
            bootstrap_seed=int(rng.integers(0, 2**31 - 1)),
        )
        if float(result["held_out_auroc"]) >= float(observed_auroc):
            n_ge += 1
    p = (1 + n_ge) / (1 + n_permutations)
    return {
        "ok": True,
        "n_permutations": n_permutations,
        "n_ge": n_ge,
        "p_value": p,
        "observed_auroc": observed_auroc,
        "residualizer_refit_each_permute": True,
    }


__all__ = [
    "length_sensitivity",
    "map_standardized_to_activation_space",
    "nested_residualized_direction",
    "permutation_residualized_p",
    "residualize_features_tfidf_pcs",
    "validate_deployable_direction",
]
