"""Activation-space residualized directions (AC1.2) — not score residualization.

Nuisance transformations (TF-IDF PCs) are fit on training folds only.
Permutation refits of the residualizer are supported for AC1.2 p-values.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.spec import N_PERMUTATIONS_MIN
from routerinterp.representations.t011_r1.lexical import fit_lexical_matrices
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


def _tfidf_pcs(
    train_texts: list[str],
    apply_texts: list[str],
    *,
    n_pcs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit TF-IDF on train texts; return (train_pcs, apply_pcs)."""
    train_x, apply_x, _meta = fit_lexical_matrices(
        train_texts, apply_texts, kind="tfidf"
    )
    train_x = np.asarray(train_x, dtype=np.float64)
    apply_x = np.asarray(apply_x, dtype=np.float64)
    # Center on train only
    mean = train_x.mean(axis=0, keepdims=True)
    train_c = train_x - mean
    apply_c = apply_x - mean
    # Economy SVD for PCs
    k = min(n_pcs, train_c.shape[0] - 1, train_c.shape[1])
    if k < 1:
        return (
            np.zeros((train_x.shape[0], 1)),
            np.zeros((apply_x.shape[0], 1)),
        )
    _u, _s, vt = np.linalg.svd(train_c, full_matrices=False)
    comps = vt[:k].T  # (V, k)
    return train_c @ comps, apply_c @ comps


def residualize_features_tfidf_pcs(
    features: np.ndarray,
    texts: list[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    n_pcs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """OLS-residualize activation features against TF-IDF PCs fit on train."""
    train_texts = [texts[i] for i in train_idx]
    # Fit PCs on train; project train+test
    all_apply = [texts[i] for i in list(train_idx) + list(test_idx)]
    train_pcs, apply_pcs = _tfidf_pcs(train_texts, all_apply, n_pcs=n_pcs)
    n_train = len(train_idx)
    test_pcs = apply_pcs[n_train:]
    # Design with intercept
    x_train = np.column_stack([np.ones(n_train), train_pcs])
    x_test = np.column_stack([np.ones(len(test_idx)), test_pcs])
    # Per-dimension OLS
    beta, *_ = np.linalg.lstsq(x_train, features[train_idx], rcond=None)
    resid_train = features[train_idx] - x_train @ beta
    resid_test = features[test_idx] - x_test @ beta
    return resid_train, resid_test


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
    """Nested topic-grouped residualized direction with held-out AUROC + CI."""
    folds = shared_outer_folds(topics)
    oof = np.full(labels.shape[0], np.nan)
    fold_dirs: list[np.ndarray] = []
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        resid_train, resid_test = residualize_features_tfidf_pcs(
            features, texts, train_idx, test_idx, n_pcs=n_pcs
        )
        # Standardize residualized features on train
        mean, scale = standardize_fit(resid_train)
        tr = standardize_apply(resid_train, mean, scale)
        te = standardize_apply(resid_test, mean, scale)
        readout = unit_difference_of_means(tr, labels[train_idx])
        # Map standardized readout → activation-space steering (IPR-03-R2 fix)
        scale_arr = np.asarray(scale, dtype=np.float64).reshape(-1)
        safe = np.where(scale_arr > 0, scale_arr, 1.0)
        steering = readout / safe
        sn = float(np.linalg.norm(steering))
        if sn > 0:
            steering = steering / sn
        fold_dirs.append(steering)
        oof[test_idx] = projections(te, readout)

    # Deployable direction: mean of unit fold steerings in activation space
    stack = np.stack(fold_dirs, axis=0)
    full_direction = stack.mean(axis=0)
    nrm = float(np.linalg.norm(full_direction))
    if nrm > 0:
        full_direction = full_direction / nrm

    finite = np.isfinite(oof)
    held_auroc = (
        float(auroc(labels[finite], oof[finite])) if finite.any() else float("nan")
    )
    boot = clustered_bootstrap_auroc(
        labels, oof, topics, seed=bootstrap_seed, n_bootstrap=n_bootstrap
    )
    return {
        "ok": True,
        "method": "nested_tfidf_pc_activation_residualized_difference_of_means",
        "n_pcs": n_pcs,
        "held_out_auroc": held_auroc,
        "ci95_low": boot.get("ci95_low"),
        "ci95_high": boot.get("ci95_high"),
        "oof_projections": oof.tolist(),
        "full_direction": full_direction.tolist(),
        "fold_directions": [d.tolist() for d in fold_dirs],
        "meets_ac12_ci_rule": bool(
            boot.get("ci95_low") is not None and float(boot["ci95_low"]) > 0.5
        ),
        "n_outer_folds": len(folds),
        "inner_fold_seed_fn": "inner_seed",
        "nuisance_fit_train_only": True,
        "maps_standardized_to_activation_space": True,
        "steering_vector": full_direction.tolist(),
        "readout_note": (
            "oof uses standardized readout; full_direction is activation-space steering"
        ),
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
) -> dict[str, Any]:
    """Permutation p with residualizer refit each permute (AC1.2)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    # Topic-blocked label permutation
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
            n_bootstrap=32,  # light CI inside permute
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


def length_sensitivity(
    *,
    labels: np.ndarray,
    lengths: np.ndarray,
    residualized_oof: np.ndarray,
    topics: list[str],
) -> dict[str, Any]:
    """Length AUROC and residualized-vs-length correlation (F7 ii / AC1)."""
    finite = np.isfinite(residualized_oof) & np.isfinite(lengths)
    length_auroc = (
        float(auroc(labels[finite], lengths[finite]))
        if finite.any()
        else (float("nan"))
    )
    # Partial: residualize oof on length within topics (simple global OLS)
    if finite.sum() < 4:
        return {"ok": False, "reason": "insufficient_finite"}
    x = np.column_stack([np.ones(int(finite.sum())), lengths[finite]])
    beta, *_ = np.linalg.lstsq(x, residualized_oof[finite], rcond=None)
    resid = residualized_oof[finite] - x @ beta
    resid_auroc = float(auroc(labels[finite], resid))
    return {
        "ok": True,
        "length_auroc": length_auroc,
        "residualized_oof_length_residual_auroc": resid_auroc,
        "n": int(finite.sum()),
    }
