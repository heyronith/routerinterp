"""F8 infrastructure: checkpoints, vectorized resampling, cost projections."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]
from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.spec import (
    BATCH_SIZE,
    ENVELOPE_CPU_ANALYSIS_USD,
    ENVELOPE_GPU_ENGINEERING_USD,
    ENVELOPE_HARDWARE_BENCHMARK_USD,
    FUNCTION_TIMEOUT_SECONDS,
    RUNTIME_TIMEOUT_FRACTION_MAX,
)

_CHECKPOINT_LOCK = threading.Lock()


def write_chunk_checkpoint(
    root: Path,
    *,
    chunk_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Write a chunk artifact and update the manifest (thread-safe)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"chunk_{chunk_id}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    manifest = root / "checkpoint_manifest.json"
    lock_path = root / "checkpoint_manifest.lock"
    with _CHECKPOINT_LOCK, lock_path.open("a+", encoding="utf-8") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            entries: list[str] = []
            if manifest.is_file():
                raw = manifest.read_text(encoding="utf-8").strip()
                if raw:
                    entries = list(json.loads(raw).get("chunks") or [])
            if chunk_id not in entries:
                entries.append(chunk_id)
            # Atomic replace avoids empty-file reads under concurrent writers.
            # The temporary name is unique per process so processes cannot
            # replace one another's temporary file.
            tmp = manifest.with_name(
                f"checkpoint_manifest.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp.write_text(
                json.dumps(
                    {
                        "ok": True,
                        "chunks": entries,
                        "resume_authorized_explicitly": True,
                        "automatic_retry_forbidden": True,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            tmp.replace(manifest)
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    return {"ok": True, "path": str(path), "chunk_id": chunk_id}


def load_checkpoint_manifest(root: Path) -> dict[str, Any]:
    manifest = Path(root) / "checkpoint_manifest.json"
    if not manifest.is_file():
        return {"ok": True, "chunks": [], "resume": False}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    chunks = [c for c in (data.get("chunks") or []) if c != "__start__"]
    data["chunks"] = chunks
    data["chunks_excluding_start"] = chunks
    return data


def vectorized_wild_multiplier(
    residuals: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> np.ndarray:
    """Rademacher multipliers (n_resamples, n_obs) — vectorized vs sequential loops."""
    rng = np.random.Generator(np.random.PCG64(seed))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, residuals.shape[0]))
    return signs * residuals[None, :]


def project_runtime(
    *,
    seconds_per_unit: float,
    n_units: int,
    timeout_seconds: float = FUNCTION_TIMEOUT_SECONDS,
    fraction_max: float = RUNTIME_TIMEOUT_FRACTION_MAX,
) -> dict[str, Any]:
    projected = float(seconds_per_unit) * int(n_units)
    limit = float(timeout_seconds) * float(fraction_max)
    return {
        "ok": projected <= limit,
        "projected_seconds": projected,
        "timeout_seconds": timeout_seconds,
        "fraction_of_timeout": projected / timeout_seconds if timeout_seconds else None,
        "max_allowed_fraction": fraction_max,
        "max_allowed_seconds": limit,
        "gate": "F8_i_full_size_benchmark_before_production",
    }


def resource_envelopes() -> dict[str, Any]:
    return {
        "ok": True,
        "cpu_representation_analysis_usd": ENVELOPE_CPU_ANALYSIS_USD,
        "hardware_benchmark_usd": ENVELOPE_HARDWARE_BENCHMARK_USD,
        "gpu_engineering_validation_usd": ENVELOPE_GPU_ENGINEERING_USD,
        "batch_size": BATCH_SIZE,
        "batch_invariance_demonstrated": False,
        "cost_model": "B=1 until batch invariance validated",
        "do_not_repeat_t012_calibration": True,
        "paid_execution_authorized": False,
        "separate_justifications": True,
    }


def authorized_resume_only(resume_flag: bool) -> None:
    from routerinterp.execution.budget import PreflightError

    if not resume_flag:
        raise PreflightError("checkpoint resume requires explicit authorization flag")
