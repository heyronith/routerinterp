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
