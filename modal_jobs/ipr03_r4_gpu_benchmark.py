"""Executable target-hardware GPU benchmark entry (F8 i) — DO NOT RUN under $0."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.authorization import (
    require_benchmark_authorized,
)
from routerinterp.representations.ipr03_r4.spec import (
    BENCHMARK_EXECUTE_ENV,
    GPU_BENCHMARK_APP_NAME,
    TASK_ID,
)

APP_NAME = GPU_BENCHMARK_APP_NAME


def run_gpu_benchmark_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """Remote body — times a small A–D pack on Path-C and returns s/forward."""
    import time

    require_benchmark_authorized()
    from routerinterp.representations.ipr03_r4.engineering_model import (
        load_verified_path_c_engineering_model,
    )

    model_path = payload.get("model_path")
    if not model_path:
        raise PreflightError("gpu benchmark requires model_path")
    model = load_verified_path_c_engineering_model(str(model_path))
    import numpy as np

    direction = np.zeros(int(model.cfg.model_dim), dtype=np.float64)
    direction[0] = 1.0
    tokens = list(range(16))
    t0 = time.perf_counter()
    n = int(payload.get("n_packs") or 2)
    for i in range(n):
        model.run_abcd_pack(
            tokens=tokens, direction=direction, dose=0.5, prompt_index=i
        )
    elapsed = time.perf_counter() - t0
    forwards = int(model.n_condition_forwards)
    return {
        "ok": True,
        "task": TASK_ID,
        "app_name": APP_NAME,
        "measured_seconds_per_forward": elapsed / max(forwards, 1),
        "n_packs": n,
        "n_condition_forwards": forwards,
        "env": BENCHMARK_EXECUTE_ENV,
        "note": "target-hardware rates for GPU runtime / chunking gate",
    }


def launch_detached_gpu_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    require_benchmark_authorized()
    raise PreflightError(
        "IPR-03-R4 GPU benchmark entry is implemented but paid launch is not "
        "authorized under the $0 prep budget; do not execute"
    )
