"""Expenditure, cancellation, and partial-result safeguards for T011-R2."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError, estimate_cost
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r2.budget import validate_budget_inputs
from routerinterp.representations.t011_r2.spec import (
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PRODUCTION_RESOURCE_SPEC,
    RUN_ID_SESSION_A,
    RUN_ID_SESSION_B,
)


def production_resource_spec() -> ResourceSpec:
    pins = PRODUCTION_RESOURCE_SPEC
    return ResourceSpec(
        cpu_cores=float(pins["cpu_cores"]),
        memory_gib=float(pins["memory_gib"]),
        gpu=str(pins["gpu"]),
        max_runtime_seconds=float(pins["max_runtime_seconds"]),
        startup_overhead_seconds=float(pins["startup_overhead_seconds"]),
        startup_timeout_seconds=float(pins["startup_timeout_seconds"]),
        scaledown_window_seconds=float(pins["scaledown_window_seconds"]),
        storage_gib_months=float(pins["storage_gib_months"]),
        network_egress_gib=float(pins["network_egress_gib"]),
        max_containers=int(pins["max_containers"]),
        min_containers=int(pins["min_containers"]),
        retries=int(pins["retries"]),
    )


def estimate_pilot_expenditure() -> dict[str, Any]:
    """Verified envelope for two independent session containers (pilot)."""
    spec = production_resource_spec()
    single = estimate_cost(spec)
    # Two independent session launches share the same resource envelope each.
    n_sessions = 2
    total = float(single.total_usd) * n_sessions
    measured_anchor = PILOT_PLANNING_CEILING_USD  # retained planning ceiling
    return {
        "n_records": PILOT_N_RECORDS,
        "n_sessions": n_sessions,
        "n_gpu_extractions": PILOT_N_RECORDS * n_sessions,
        "resource_spec": spec.__dict__,
        "single_session_envelope_usd": float(single.total_usd),
        "paired_sessions_envelope_usd": total,
        "retained_pilot_ceiling_usd": measured_anchor,
        "within_retained_ceiling": total <= measured_anchor + 1e-12,
        "pricing_retrieved_date": single.pricing_retrieved_date,
        "pricing_source_url": single.pricing_source_url,
        "run_ids": [RUN_ID_SESSION_A, RUN_ID_SESSION_B],
        "note": (
            "Envelope uses T010-aligned L40S ResourceSpec × 2 independent "
            "session containers. Retained pilot ceiling remains $1.69 and is "
            "not authorized for spend under this $0 task."
        ),
    }


def assert_cumulative_budget(
    *,
    projected_usd: Any,
    already_spent_usd: Any = 0.0,
    ceiling_usd: Any = PILOT_PLANNING_CEILING_USD,
) -> dict[str, float]:
    parsed = validate_budget_inputs(
        projected_usd=projected_usd,
        ceiling_usd=ceiling_usd,
        already_spent_usd=already_spent_usd,
    )
    cumulative = parsed["already_spent_usd"] + parsed["projected_usd"]
    if not math.isfinite(cumulative):
        raise PreflightError(f"Non-finite cumulative spend: {cumulative!r}")
    if cumulative > parsed["ceiling_usd"] + 1e-12:
        raise PreflightError(
            f"cumulative projected spend ${cumulative:.4f} exceeds ceiling "
            f"${parsed['ceiling_usd']:.4f}"
        )
    return {**parsed, "cumulative_usd": cumulative}


class CancelToken:
    """Cooperative cancellation flag for interrupted extraction."""

    def __init__(self) -> None:
        self._cancelled = False
        self.reason: str | None = None

    def cancel(self, reason: str = "cancel_requested") -> None:
        self._cancelled = True
        self.reason = reason

    @property
    def cancelled(self) -> bool:
        return self._cancelled


def write_session_checkpoint(
    directory: Path,
    *,
    session_id: str,
    completed_ids: list[str],
    pending_ids: list[str],
    status: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "checkpoint.json"
    payload = {
        "session_id": session_id,
        "completed_ids": list(completed_ids),
        "pending_ids": list(pending_ids),
        "n_completed": len(completed_ids),
        "n_pending": len(pending_ids),
        "status": status,
        "updated_at_unix": time.time(),
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_session_checkpoint(directory: Path) -> dict[str, Any] | None:
    path = directory / "checkpoint.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
