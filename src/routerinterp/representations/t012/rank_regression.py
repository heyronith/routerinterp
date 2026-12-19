"""T012-D primary adjusted estimand: rank regression with FE + nuisances."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based midranks for ties (matches T011-R2 metrics)."""
    values = np.asarray(values, dtype=float)
    n = values.size
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def tie_aware_ranks_within_groups(
    values: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    """Average ranks within each group (source iteration); NaN-safe."""
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for g in sorted(set(groups.tolist())):
        mask = groups == g
        block = values[mask]
        if not np.isfinite(block).all():
            raise PreflightError("non-finite values in rank block")
        out[mask] = _average_ranks(block)
    return out


def _one_hot(levels: np.ndarray) -> tuple[np.ndarray, list[str]]:
    uniq = sorted(set(levels.tolist()))
    idx = {u: i for i, u in enumerate(uniq)}
    mat = np.zeros((len(levels), len(uniq)), dtype=np.float64)
    for i, u in enumerate(levels):
        mat[i, idx[u]] = 1.0
    return mat, [str(u) for u in uniq]


def demean_within_cells(
    y: np.ndarray,
    x: np.ndarray,
    cell_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Within topic×iteration demeaning (absorb FE)."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    cells = np.asarray(cell_ids)
    y_d = np.zeros_like(y)
    x_d = np.zeros_like(x)
    singleton = 0
    n_cells = 0
    for c in sorted(set(cells.tolist())):
        mask = cells == c
        n = int(np.sum(mask))
        n_cells += 1
        if n < 2:
            singleton += 1
            y_d[mask] = 0.0
            x_d[mask] = 0.0
            continue
        y_d[mask] = y[mask] - y[mask].mean()
        x_d[mask] = x[mask] - x[mask].mean(axis=0, keepdims=True)
    meta = {
        "n_cells": n_cells,
        "n_singleton_cells": singleton,
        "singleton_cells_zeroed": True,
    }
    return y_d, x_d, meta


def ols_focus_coefficient(
    y: np.ndarray,
    x_focus: np.ndarray,
    x_nuisance: np.ndarray | None = None,
    *,
    allow_nuisance_column_drop: bool = False,
) -> dict[str, Any]:
    """OLS of y on [focus, nuisance]; return focus coef and residuals."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    xf = np.asarray(x_focus, dtype=np.float64).reshape(-1, 1)
    if x_nuisance is None or np.asarray(x_nuisance).size == 0:
        xn = np.zeros((y.shape[0], 0), dtype=np.float64)
    else:
        xn = np.asarray(x_nuisance, dtype=np.float64)
        if xn.ndim == 1:
            xn = xn.reshape(-1, 1)
    kept_nuisance: list[int] = []
    cols = []
    for j in range(xn.shape[1]):
        col = xn[:, j]
        if float(np.linalg.norm(col)) > 1e-10 and float(np.std(col)) > 1e-10:
            kept_nuisance.append(j)
            cols.append(col)
    if xn.shape[1] and len(kept_nuisance) < xn.shape[1]:
        if not allow_nuisance_column_drop:
            raise PreflightError(
                f"rank deficiency: {xn.shape[1]-len(kept_nuisance)} nuisance "
                "columns degenerate after FE; refuse silent omit"
            )
    xn = np.column_stack(cols) if cols else np.zeros((y.shape[0], 0))
    design = np.column_stack([np.ones(y.shape[0]), xf, xn])
    rank = int(np.linalg.matrix_rank(design, tol=1e-8))
    if rank < design.shape[1]:
        raise PreflightError(
            f"rank deficiency in OLS design: rank={rank} cols={design.shape[1]}"
        )
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ beta
    resid = y - fitted
    return {
        "intercept": float(beta[0]),
        "focus": float(beta[1]),
        "nuisance": [float(v) for v in beta[2:]],
        "residuals": resid,
        "fitted": fitted,
        "design": design,
        "beta": beta,
        "n": int(y.shape[0]),
        "k": int(design.shape[1]),
        "rank": rank,
        "nuisance_columns_kept": kept_nuisance,
    }


# Absolute cluster hat-trace tr(H_c) sums to k; balanced designs therefore have
# mean leverage ≈ k/G, which routinely exceeds 0.5 when k ≳ G/2. Absolute
# thresholds falsely mark identifiable balanced panels as unreliable.
MAX_CLUSTER_LEVERAGE_SHARE = 0.30  # max tr(H_c)/k; balanced ≈ 1/G
MAX_CLUSTER_LEVERAGE_IMBALANCE = 3.0  # max/mean; balanced ≈ 1


def cluster_robust_se_focus(
    *,
    design: np.ndarray,
    residuals: np.ndarray,
    clusters: np.ndarray,
    focus_col: int = 1,
) -> dict[str, Any]:
    """Small-cluster CRVE SE for focus coefficient + leverage diagnostics.

    Diagnostic uses the cluster's share of total hat-matrix trace
    (``tr(H_c)/k``) and the max/mean imbalance ratio — not absolute
    ``tr(H_c)``. Balanced, identifiable designs remain conclusive.
    """
    x = np.asarray(design, dtype=np.float64)
    e = np.asarray(residuals, dtype=np.float64)
    clusters = np.asarray(clusters)
    n, k = x.shape
    xtx_inv = np.linalg.pinv(x.T @ x)
    meat = np.zeros((k, k), dtype=np.float64)
    uniq = sorted(set(clusters.tolist()))
    g = len(uniq)
    leverages: list[float] = []
    for c in uniq:
        mask = clusters == c
        xi = x[mask]
        ei = e[mask].reshape(-1, 1)
        score = xi.T @ ei
        meat += score @ score.T
        h = float(np.trace(xi @ xtx_inv @ xi.T))
        leverages.append(h)
    # HC1-style small-sample factor with cluster correction
    if g <= 1 or n <= k:
        raise PreflightError("insufficient clusters/df for CRVE")
    scale = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    se = float(np.sqrt(max(vcov[focus_col, focus_col], 0.0)))
    max_lev = float(max(leverages)) if leverages else None
    mean_lev = float(np.mean(leverages)) if leverages else None
    # shares sum to 1 (total hat-trace = k)
    shares = [h / float(k) for h in leverages] if k > 0 else []
    max_share = float(max(shares)) if shares else None
    imbalance = (
        float(max_lev / mean_lev)
        if max_lev is not None and mean_lev is not None and mean_lev > 0
        else None
    )
    unreliable = bool(
        (max_share is not None and max_share > MAX_CLUSTER_LEVERAGE_SHARE)
        or (
            imbalance is not None
            and imbalance > MAX_CLUSTER_LEVERAGE_IMBALANCE
            and max_share is not None
            and max_share > (2.0 / max(g, 1))
        )
    )
    return {
        "se": se,
        "n_clusters": g,
        "n_params": int(k),
        "scale": float(scale),
        "max_cluster_leverage": max_lev,
        "mean_cluster_leverage": mean_lev,
        "max_cluster_leverage_share": max_share,
        "cluster_leverage_imbalance": imbalance,
        "leverage_threshold_share": MAX_CLUSTER_LEVERAGE_SHARE,
        "leverage_threshold_imbalance": MAX_CLUSTER_LEVERAGE_IMBALANCE,
        "unreliable_inference": unreliable,
        "variance_estimator": "cluster_robust_HC1_small_G",
        "leverage_measure": "share_of_hat_trace_and_imbalance",
    }


def fit_adjusted_rank_regression(
    *,
    y_raw: np.ndarray,
    x_raw: np.ndarray,
    t_index: np.ndarray,
    topics: list[str],
    lexical_pcs: np.ndarray,
    y_prev: np.ndarray,
    allow_nuisance_column_drop: bool = False,
) -> dict[str, Any]:
    """Full adjusted estimand fit (within-t ranks + topic×t FE + nuisances)."""
    y_rank = tie_aware_ranks_within_groups(y_raw, t_index)
    x_rank = tie_aware_ranks_within_groups(x_raw, t_index)
    cell = np.asarray([f"{topics[i]}::{int(t_index[i])}" for i in range(len(topics))])
    pcs = np.asarray(lexical_pcs, dtype=np.float64)
    if pcs.ndim != 2 or pcs.shape[0] != len(y_raw):
        raise PreflightError("lexical PCs misaligned with pair rows")
    if pcs.shape[1] < 1:
        raise PreflightError(f"expected lexical PCs, got shape {pcs.shape}")
    y_prev_a = np.asarray(y_prev, dtype=np.float64).reshape(-1)
    nuisance = np.column_stack([pcs, y_prev_a])
    y_d, x_all_d, fe_meta = demean_within_cells(
        y_rank,
        np.column_stack([x_rank, nuisance]),
        cell,
    )
    x_focus_d = x_all_d[:, 0]
    x_nuis_d = x_all_d[:, 1:]
    # Drop all-zero rows from singleton cells for identification clarity
    keep = np.any(np.abs(x_all_d) > 1e-15, axis=1) | (np.abs(y_d) > 1e-15)
    if int(np.sum(keep)) < x_all_d.shape[1] + 2:
        raise PreflightError("too few non-singleton observations after FE demeaning")
    fit = ols_focus_coefficient(
        y_d[keep],
        x_focus_d[keep],
        x_nuis_d[keep],
        allow_nuisance_column_drop=allow_nuisance_column_drop,
    )
    clusters = np.asarray(topics)[keep]
    se_info = cluster_robust_se_focus(
        design=fit["design"],
        residuals=fit["residuals"],
        clusters=clusters,
        focus_col=1,
    )
    t_stat = fit["focus"] / se_info["se"] if se_info["se"] > 0 else np.nan
    return {
        "ok": True,
        "adjusted": True,
        "focus": fit["focus"],
        "t_stat": float(t_stat) if np.isfinite(t_stat) else None,
        "se": se_info["se"],
        "cluster_se": se_info,
        "fe_meta": fe_meta,
        "n_used": fit["n"],
        "k": fit["k"],
        "rank": fit["rank"],
        "y_demeaned": y_d,
        "x_focus_demeaned": x_focus_d,
        "x_nuisance_demeaned": fit["design"][:, 2:],  # columns retained after QC
        "x_nuisance_demeaned_full": x_nuis_d,
        "keep_mask": keep,
        "clusters_full": np.asarray(topics),
        "fit": fit,
        "y_rank": y_rank,
        "x_rank": x_rank,
    }


def fit_unadjusted_rank_regression(
    *,
    y_raw: np.ndarray,
    x_raw: np.ndarray,
    t_index: np.ndarray,
    topics: list[str],
) -> dict[str, Any]:
    """Unadjusted: within-t ranks + topic×t FE only (no lexical/prev routing)."""
    y_rank = tie_aware_ranks_within_groups(y_raw, t_index)
    x_rank = tie_aware_ranks_within_groups(x_raw, t_index)
    cell = np.asarray([f"{topics[i]}::{int(t_index[i])}" for i in range(len(topics))])
    y_d, x_d, fe_meta = demean_within_cells(y_rank, x_rank.reshape(-1, 1), cell)
    keep = (np.abs(x_d[:, 0]) > 1e-15) | (np.abs(y_d) > 1e-15)
    fit = ols_focus_coefficient(y_d[keep], x_d[keep, 0], None)
    clusters = np.asarray(topics)[keep]
    se_info = cluster_robust_se_focus(
        design=fit["design"],
        residuals=fit["residuals"],
        clusters=clusters,
        focus_col=1,
    )
    t_stat = fit["focus"] / se_info["se"] if se_info["se"] > 0 else np.nan
    return {
        "ok": True,
        "adjusted": False,
        "focus": fit["focus"],
        "t_stat": float(t_stat) if np.isfinite(t_stat) else None,
        "se": se_info["se"],
        "cluster_se": se_info,
        "fe_meta": fe_meta,
        "n_used": fit["n"],
        "keep_mask": keep,
        "clusters_full": np.asarray(topics),
        "fit": fit,
        "y_demeaned": y_d,
        "x_focus_demeaned": x_d[:, 0],
        "x_nuisance_demeaned": np.zeros((len(y_d), 0)),
        "y_rank": y_rank,
        "x_rank": x_rank,
    }
