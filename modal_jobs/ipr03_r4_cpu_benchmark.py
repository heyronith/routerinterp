"""Executable target-hardware CPU benchmark entry (F8 i) — DO NOT RUN under $0.

Measures seconds/nested-unit and seconds/permutation on the target Modal CPU
shape. Authorization and paid execution remain off until separately approved.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.authorization import (
    require_benchmark_authorized,
)
from routerinterp.representations.ipr03_r4.spec import (
    BENCHMARK_EXECUTE_ENV,
    CPU_BENCHMARK_APP_NAME,
    TASK_ID,
)

APP_NAME = CPU_BENCHMARK_APP_NAME


def run_cpu_benchmark_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """Remote body — times a bounded nested/perm microbench and writes rates."""
    import time

    import numpy as np

    from routerinterp.representations.ipr03_r2.residual_direction import (
        _fit_fold_residualizers,
        permutation_residualized_p,
    )
    from routerinterp.representations.t011_r1.nested import shared_outer_folds

    require_benchmark_authorized()
    n = int(payload.get("n_records") or 64)
    dim = int(payload.get("dim") or 64)
    n_perm = int(payload.get("n_permutations") or 8)
    rng = np.random.default_rng(0)
    features = rng.normal(size=(n, dim))
    labels = rng.integers(0, 2, size=n)
    topics = [f"t{i % 8}" for i in range(n)]
    texts = [f"bench text {i} unique {i}" for i in range(n)]
    folds = shared_outer_folds(topics)
    t0 = time.perf_counter()
    cached = _fit_fold_residualizers(features, texts, folds, n_pcs=4)
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    permutation_residualized_p(
        features=features,
        labels=labels,
        topics=topics,
        texts=texts,
        observed_auroc=0.6,
        n_permutations=n_perm,
        residualizer_cache=cached,
    )
    t_perm = time.perf_counter() - t1
    return {
        "ok": True,
        "task": TASK_ID,
        "app_name": APP_NAME,
        "measured_seconds_per_nested_unit": t_fit,
        "measured_seconds_per_perm": t_perm / max(n_perm, 1),
        "n_records": n,
        "n_permutations": n_perm,
        "env": BENCHMARK_EXECUTE_ENV,
        "note": "target-hardware rates for CPU runtime gate",
    }


def launch_detached_cpu_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    """Launch stub — refuses unless benchmark authorization is set."""
    require_benchmark_authorized()
    raise PreflightError(
        "IPR-03-R4 CPU benchmark entry is implemented but paid launch is not "
        "authorized under the $0 prep budget; do not execute"
    )
