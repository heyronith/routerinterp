"""Local versus Modal worker-kernel numerical equivalence."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.t011_r1.nested import _permutation_job
from routerinterp.representations.t011_r1.spec import SOLVER_EQUIVALENCE_ATOL


def job_to_payload(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": int(job["index"]),
        "seed": int(job["seed"]),
        "labels": np.asarray(job["labels"], dtype=int).tolist(),
        "topics": list(job["topics"]),
        "features": np.asarray(job["features"], dtype=float).tolist(),
    }


def payload_to_job(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": int(payload["index"]),
        "seed": int(payload["seed"]),
        "labels": np.asarray(payload["labels"], dtype=int),
        "topics": list(payload["topics"]),
        "features": np.asarray(payload["features"], dtype=float),
    }


def _close(left: Any, right: Any, *, atol: float) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, (int, np.integer)) and isinstance(right, (int, np.integer)):
        return int(left) == int(right)
    if isinstance(left, float) or isinstance(right, float):
        return abs(float(left) - float(right)) <= atol
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _close(a, b, atol=atol) for a, b in zip(left, right, strict=True)
        )
    return left == right


def compare_permutation_rows(
    local_row: dict[str, Any],
    remote_row: dict[str, Any],
    *,
    atol: float = SOLVER_EQUIVALENCE_ATOL,
) -> dict[str, Any]:
    keys = (
        "index",
        "probe_auroc",
        "direction_auroc",
        "selected_c",
        "outer_fold_seed",
    )
    mismatches = [
        key
        for key in keys
        if not _close(local_row.get(key), remote_row.get(key), atol=atol)
    ]
    return {
        "ok": not mismatches,
        "atol": atol,
        "mismatches": mismatches,
        "local_index": local_row.get("index"),
        "remote_index": remote_row.get("index"),
    }


def synthetic_equivalence_job(*, seed: int = 7) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    n = 40
    topics = [f"t{i // 2}" for i in range(n)]
    labels = np.array([i % 2 for i in range(n)], dtype=int)
    features = rng.normal(size=(n, 6))
    features[:, 0] += labels * 0.8
    return {
        "index": 0,
        "seed": seed,
        "labels": labels,
        "topics": topics,
        "features": features,
    }


def local_modal_kernel_equivalence(*, seed: int = 7) -> dict[str, Any]:
    """Same worker kernel on native arrays and on a Modal-serialized payload."""
    job = synthetic_equivalence_job(seed=seed)
    local_row = _permutation_job(job)
    remote_row = _permutation_job(payload_to_job(job_to_payload(job)))
    repeat_row = _permutation_job(job)
    payload_report = compare_permutation_rows(local_row, remote_row)
    repeat_report = compare_permutation_rows(local_row, repeat_row, atol=0.0)
    return {
        "ok": bool(payload_report["ok"] and repeat_report["ok"]),
        "payload_roundtrip": payload_report,
        "local_repeat": repeat_report,
        "kernel": "t011_r1.nested._permutation_job",
        "gpu": False,
        "test_narratives_accessed": False,
    }
