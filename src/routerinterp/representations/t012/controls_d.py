"""T012-D matched controls: per-iteration ensembles + affect-orthogonal semantics."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t012.spec_d import (
    CONTROL_DIRECTION_SEED,
    N_RANDOM_ENSEMBLE,
    N_SEMANTIC_ENSEMBLE,
)


def _unit(v: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(v))
    if nrm <= 0:
        raise PreflightError("zero-norm direction")
    return v / nrm


def build_per_iteration_random_ensembles(
    activations_by_iter: dict[int, np.ndarray],
    *,
    n_ensemble: int = N_RANDOM_ENSEMBLE,
    seed: int = CONTROL_DIRECTION_SEED,
) -> dict[str, Any]:
    """Covariance-matched and isotropic directions per source iteration."""
    cov_dirs: dict[int, list[np.ndarray]] = {}
    iso_dirs: dict[int, list[np.ndarray]] = {}
    norms: dict[str, list[float]] = {"covariance_matched": [], "isotropic": []}
    for t, acts in sorted(activations_by_iter.items()):
        x = np.asarray(acts, dtype=np.float64)
        if x.ndim != 2:
            raise PreflightError("activations_by_iter must be N×D")
        rng = np.random.Generator(np.random.PCG64(seed + 1000 + int(t)))
        xc = x - x.mean(axis=0, keepdims=True)
        cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.clip(evals, 0.0, None)
        scale = evecs * np.sqrt(evals)[None, :]
        cov_list: list[np.ndarray] = []
        iso_list: list[np.ndarray] = []
        for _ in range(n_ensemble):
            z = rng.normal(size=x.shape[1])
            v = _unit(scale @ z)
            u = _unit(rng.normal(size=x.shape[1]))
            cov_list.append(v)
            iso_list.append(u)
            norms["covariance_matched"].append(float(np.linalg.norm(v)))
            norms["isotropic"].append(float(np.linalg.norm(u)))
        cov_dirs[int(t)] = cov_list
        iso_dirs[int(t)] = iso_list
    return {
        "covariance_matched_by_iteration": cov_dirs,
        "isotropic_by_iteration": iso_dirs,
        "norms": {
            "covariance_matched_mean": float(np.mean(norms["covariance_matched"])),
            "isotropic_mean": float(np.mean(norms["isotropic"])),
            "all_unit": True,
        },
        "n_ensemble": n_ensemble,
        "seed": seed,
    }


def semantic_orthogonal_to_affect(
    activations: np.ndarray,
    affect_directions: list[np.ndarray],
    *,
    n_directions: int = N_SEMANTIC_ENSEMBLE,
    seed: int = CONTROL_DIRECTION_SEED,
) -> dict[str, Any]:
    """Discovery PCA directions orthogonalized against frozen affect subspace."""
    x = np.asarray(activations, dtype=np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    affect = [np.asarray(a, dtype=np.float64).reshape(-1) for a in affect_directions]
    # Orthonormalize affect subspace (modified Gram-Schmidt)
    basis: list[np.ndarray] = []
    for a in affect:
        v = a.copy()
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-10:
            basis.append(v / nrm)

    def project_out(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        for b in basis:
            out = out - float(np.dot(out, b)) * b
        return out

    dirs: list[np.ndarray] = []
    max_abs_cos = 0.0
    residual_vars: list[float] = []
    for i in range(min(n_directions * 3, evecs.shape[1])):
        v = project_out(evecs[:, order[i]])
        nrm = float(np.linalg.norm(v))
        if nrm < 1e-10:
            continue
        v = v / nrm
        cosines = [
            abs(float(np.dot(v, a / (np.linalg.norm(a) + 1e-15))))
            for a in affect
        ]
        max_abs_cos = max(max_abs_cos, max(cosines) if cosines else 0.0)
        # residual variance along direction
        proj = xc @ v
        residual_vars.append(float(np.var(proj)))
        dirs.append(v)
        if len(dirs) >= n_directions:
            break
    rng = np.random.Generator(np.random.PCG64(seed + 17))
    while len(dirs) < n_directions:
        u = project_out(rng.normal(size=x.shape[1]))
        nrm = float(np.linalg.norm(u))
        if nrm < 1e-12:
            break
        u = u / nrm
        dirs.append(u)
    return {
        "directions": dirs,
        "n_directions": len(dirs),
        "max_abs_cos_to_affect": float(max_abs_cos),
        "affect_subspace_rank": len(basis),
        "residual_variance_mean": (
            float(np.mean(residual_vars)) if residual_vars else None
        ),
        "construction": "discovery_pca_orthogonalized_to_frozen_affect_subspace",
        "seed": seed,
    }
