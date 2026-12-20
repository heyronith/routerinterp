"""Target-hardware CPU benchmark for the nested IPR-03 analysis workload.

Launch is refused while benchmark authorization is disabled. When authorization
is present, launch proceeds through the IPR-03 lifecycle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.representations.ipr03_r2.authorization import (
    require_benchmark_authorized,
)
from routerinterp.representations.ipr03_r4.lifecycle import (
    ProductionModalBackend,
    execute_lifecycle,
)
from routerinterp.representations.ipr03_r4.spec import (
    BENCHMARK_EXECUTE_ENV,
    CPU_BENCHMARK_APP_NAME,
    TASK_ID,
)

APP_NAME = CPU_BENCHMARK_APP_NAME
DISCOVERY_DIM = 1536
DISCOVERY_RECORDS = 840


def benchmark_nested_analysis(
    *,
    n_records: int = DISCOVERY_RECORDS,
    dim: int = DISCOVERY_DIM,
    n_permutations: int = 2,
    n_bootstrap: int = 32,
) -> dict[str, Any]:
    """Time ``run_single_contrast`` on representative discovery dimensions."""
    import itertools
    import string
    import time

    import numpy as np

    from routerinterp.representations.ipr03_r2.nine_contrast import run_single_contrast

    cats = [
        "desperation",
        "relaxation",
        "calmness",
        "frustration",
        "anxiety",
        "fear",
        "neutral",
    ]
    rng = np.random.default_rng(0)
    alpha = ["".join(p) for p in itertools.product(string.ascii_lowercase, repeat=4)]
    records, texts, topics, feats = [], [], [], []
    per = max(1, n_records // len(cats))
    for ci, cat in enumerate(cats):
        for i in range(per):
            topic = f"topic_{i % 8}"
            records.append(
                {
                    "record_id": f"{cat}-{i}",
                    "research_category": cat,
                    "topic": topic,
                    "partition": "discovery",
                }
            )
            own = alpha[ci * 40 : (ci + 1) * 40]
            texts.append(
                " ".join(
                    list(rng.choice(alpha[1000:1300], 30)) + list(rng.choice(own, 10))
                )
            )
            topics.append(topic)
            vec = rng.normal(size=dim)
            vec[ci] += 1.5
            feats.append(vec)
    features = np.asarray(feats)
    contrast = "desperation_versus_other_affect"
    t0 = time.perf_counter()
    result = run_single_contrast(
        contrast=contrast,
        features=features,
        records=records,
        texts=texts,
        topics=topics,
        n_bootstrap=n_bootstrap,
        n_permutations=0,
    )
    nested_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    if n_permutations > 0:
        run_single_contrast(
            contrast=contrast,
            features=features,
            records=records,
            texts=texts,
            topics=topics,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
        )
    perm_seconds = time.perf_counter() - t1
    extra = max(perm_seconds - nested_seconds, 0.0)
    return {
        "ok": bool(result.get("ok")),
        "workload": "nested_contrast_analysis",
        "contrast": contrast,
        "n_records": len(records),
        "dim": dim,
        "n_bootstrap": n_bootstrap,
        "n_permutations": n_permutations,
        "measured_seconds_per_nested_unit": nested_seconds,
        "measured_seconds_per_perm": extra / max(n_permutations, 1),
        "includes": [
            "nested_logistic",
            "tfidf",
            "bag_of_words",
            "residualized_direction",
            "paired_bootstrap",
            "permutations",
        ],
    }


def run_cpu_benchmark_remote(payload: dict[str, Any]) -> dict[str, Any]:
    require_benchmark_authorized()
    measured = benchmark_nested_analysis(
        n_records=int(payload.get("n_records") or DISCOVERY_RECORDS),
        dim=int(payload.get("dim") or DISCOVERY_DIM),
        n_permutations=int(payload.get("n_permutations") or 2),
        n_bootstrap=int(payload.get("n_bootstrap") or 32),
    )
    return {
        **measured,
        "task": TASK_ID,
        "app_name": APP_NAME,
        "env": BENCHMARK_EXECUTE_ENV,
    }


def launch_detached_cpu_benchmark(
    payload: dict[str, Any],
    *,
    backend: Any | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    require_benchmark_authorized()
    chosen = backend or ProductionModalBackend()
    return execute_lifecycle(
        kind="cpu_benchmark",
        payload=payload,
        backend=chosen,
        output_dir=Path(
            output_dir or payload.get("lifecycle_dir") or "/tmp/ipr03_r4_cpu_benchmark"
        ),
        remote_volume_path=str(
            payload.get("remote_volume_path") or "ipr03_r4/cpu_benchmark"
        ),
        reservation_usd=float(payload.get("reservation_usd") or 0.0),
        run_id=payload.get("run_id"),
    )
