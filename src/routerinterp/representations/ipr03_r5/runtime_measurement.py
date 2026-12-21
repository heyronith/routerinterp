"""Runtime measurement recorded by the first production-analysis chunk.

The standalone CPU production-statistics calibration stage is cancelled.
The first authorized production-analysis chunk executes production units at
the frozen statistical settings and records their duration. Later chunks use
that measurement to build bounded chunk plans. Completed unit checkpoints
remain available for subsequent aggregation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError

MEASUREMENT_FILE = "production_runtime_measurement.json"
FIRST_CHUNK_ID = "chunk_0000"
FIRST_CHUNK_UNITS = 1
STANDALONE_CALIBRATION_CANCELLED = True


def refuse_standalone_calibration() -> None:
    raise PreflightError(
        "standalone CPU production-statistics calibration is cancelled; "
        "runtime measurement is integrated into the first authorized "
        "production-analysis chunk"
    )


def measurement_path(output_dir: Path) -> Path:
    return Path(output_dir) / MEASUREMENT_FILE


def unit_timing_path(checkpoint_root: Path, unit_id: str) -> Path:
    return Path(checkpoint_root) / f"chunk_{unit_id}.timing.json"


def write_unit_timing(
    checkpoint_root: Path,
    *,
    unit_id: str,
    seconds: float,
    n_bootstrap: int,
    n_permutations: int,
    binding_sha256: str,
    execution_git_sha: str | None,
    invocation_id: str | None,
    campaign_id: str | None,
) -> dict[str, Any]:
    """Persist a completed unit's duration beside its checkpoint."""
    import hashlib

    checkpoint = Path(checkpoint_root) / f"chunk_{unit_id}.json"
    if not checkpoint.is_file():
        raise PreflightError(f"unit checkpoint missing before timing record: {unit_id}")
    if float(seconds) <= 0:
        raise PreflightError("unit timing must be positive")
    record = {
        "unit_id": unit_id,
        "seconds": float(seconds),
        "n_bootstrap": int(n_bootstrap),
        "n_permutations": int(n_permutations),
        "binding_sha256": binding_sha256,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_path": checkpoint.name,
        "execution_git_sha": execution_git_sha,
        "invocation_id": invocation_id,
        "campaign_id": campaign_id,
        "stored_alongside_checkpoint": True,
    }
    path = unit_timing_path(checkpoint_root, unit_id)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return record


def load_unit_timing(
    checkpoint_root: Path, *, unit_id: str, binding_sha256: str
) -> dict[str, Any] | None:
    import hashlib

    path = unit_timing_path(checkpoint_root, unit_id)
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("unit_id") != unit_id:
        raise PreflightError(f"unit timing identity differs for {unit_id}")
    if record.get("binding_sha256") != binding_sha256:
        raise PreflightError(f"unit timing for {unit_id} belongs to another workload")
    checkpoint = Path(checkpoint_root) / f"chunk_{unit_id}.json"
    if not checkpoint.is_file():
        raise PreflightError(f"unit checkpoint missing for timing record: {unit_id}")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != record.get("checkpoint_sha256"):
        raise PreflightError(
            f"unit timing for {unit_id} does not match its checkpoint hash"
        )
    if record.get("seconds") is None or float(record["seconds"]) <= 0:
        raise PreflightError(f"unit timing for {unit_id} has no duration")
    return record


def load_runtime_measurement(
    output_dir: Path, *, binding_sha256: str
) -> dict[str, Any] | None:
    path = measurement_path(output_dir)
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("binding_sha256") != binding_sha256:
        raise PreflightError(
            "production runtime measurement belongs to another workload"
        )
    seconds = record.get("seconds_per_unit")
    if seconds is None or float(seconds) <= 0:
        raise PreflightError("production runtime measurement has no unit duration")
    return record


def first_chunk_plan(
    unit_ids: list[str], *, timeout_seconds: float, limit_fraction: float
) -> dict[str, Any]:
    if not unit_ids:
        raise PreflightError("first production chunk requires workload units")
    first_units = list(unit_ids[:FIRST_CHUNK_UNITS])
    remaining = list(unit_ids[FIRST_CHUNK_UNITS:])
    chunks = [
        {
            "chunk_id": FIRST_CHUNK_ID,
            "unit_ids": first_units,
            "projected_seconds": None,
            "runtime_measurement": True,
        }
    ]
    if remaining:
        chunks.append(
            {
                "chunk_id": "chunk_0001",
                "unit_ids": remaining,
                "projected_seconds": None,
                "runtime_measurement": False,
                "requires_first_chunk_measurement": True,
            }
        )
    return {
        "ok": True,
        "chunk_limit_seconds": float(timeout_seconds) * float(limit_fraction),
        "timeout_seconds": float(timeout_seconds),
        "projected_seconds": None,
        "n_chunks": len(chunks),
        "chunks": chunks,
        "bounded": True,
        "runtime_measurement_pending": True,
        "authorization_flag_used": False,
    }


def measured_chunk_plan(
    unit_ids: list[str],
    *,
    seconds_per_unit: float,
    timeout_seconds: float,
    limit_fraction: float,
) -> dict[str, Any]:
    """Plan later chunks while retaining the first measurement chunk."""
    if not unit_ids:
        raise PreflightError("chunk plan requires at least one work unit")
    limit = float(timeout_seconds) * float(limit_fraction)
    per_unit = float(seconds_per_unit)
    if per_unit <= 0:
        raise PreflightError("measured unit duration must be positive")
    if per_unit > limit + 1e-9:
        raise PreflightError(
            f"measured production unit takes {per_unit:.1f}s, "
            f"above chunk limit {limit:.1f}s; completed first-chunk "
            "computations remain preserved"
        )
    chunks = [
        {
            "chunk_id": FIRST_CHUNK_ID,
            "unit_ids": list(unit_ids[:FIRST_CHUNK_UNITS]),
            "projected_seconds": per_unit * FIRST_CHUNK_UNITS,
            "runtime_measurement": True,
        }
    ]
    remaining = list(unit_ids[FIRST_CHUNK_UNITS:])
    capacity = max(1, int(limit // per_unit))
    for start in range(0, len(remaining), capacity):
        ids = remaining[start : start + capacity]
        chunks.append(
            {
                "chunk_id": f"chunk_{len(chunks):04d}",
                "unit_ids": ids,
                "projected_seconds": per_unit * len(ids),
                "runtime_measurement": False,
            }
        )
    return {
        "ok": True,
        "chunk_limit_seconds": limit,
        "timeout_seconds": float(timeout_seconds),
        "projected_seconds": per_unit * len(unit_ids),
        "seconds_per_unit": per_unit,
        "n_chunks": len(chunks),
        "chunks": chunks,
        "bounded": True,
        "runtime_measurement_pending": False,
        "authorization_flag_used": False,
    }


def write_runtime_measurement(
    output_dir: Path,
    *,
    binding_sha256: str,
    unit_timings: list[dict[str, Any]],
    n_bootstrap: int,
    n_permutations: int,
    timeout_seconds: float,
    limit_fraction: float,
    invocation_id: str | None,
    campaign_id: str | None,
    execution_git_sha: str | None = None,
) -> dict[str, Any]:
    if not unit_timings:
        raise PreflightError("runtime measurement requires a completed unit")
    durations = [float(row["seconds"]) for row in unit_timings]
    if any(value <= 0 for value in durations):
        raise PreflightError("runtime measurement durations must be positive")
    seconds_per_unit = max(durations)
    limit = float(timeout_seconds) * float(limit_fraction)
    record = {
        "source": "first authorized production-analysis chunk",
        "standalone_calibration": "cancelled",
        "binding_sha256": binding_sha256,
        "chunk_id": FIRST_CHUNK_ID,
        "n_bootstrap": int(n_bootstrap),
        "n_permutations": int(n_permutations),
        "unit_timings": unit_timings,
        "seconds_per_unit": seconds_per_unit,
        "seconds_per_unit_rule": "maximum observed duration of completed units",
        "timeout_seconds": float(timeout_seconds),
        "chunk_limit_seconds": limit,
        "unit_within_chunk_limit": seconds_per_unit <= limit,
        "invocation_id": invocation_id,
        "campaign_id": campaign_id,
        "execution_git_sha": execution_git_sha,
        "recorded_at": time.time(),
        "completed_statistical_computations_preserved": True,
    }
    path = measurement_path(output_dir)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return record
