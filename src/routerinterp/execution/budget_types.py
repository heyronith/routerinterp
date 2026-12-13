"""Shared execution types (no I/O)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class PreflightError(ValueError):
    """Remote submission is blocked."""


def repo_root() -> Path:
    env = os.environ.get("ROUTERINTERP_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ResourceSpec:
    cpu_cores: float
    memory_gib: float
    gpu: str | None
    max_runtime_seconds: float
    startup_overhead_seconds: float
    scaledown_window_seconds: float
    startup_timeout_seconds: float = 120.0
    storage_gib_months: float = 0.0
    network_egress_gib: float = 0.0
    max_containers: int = 1
    min_containers: int = 0
    retries: int = 0


@dataclass(frozen=True)
class Authorization:
    task_id: str
    run_id: str
    authorized_budget_usd: float | None = None
    remaining_budget_usd: float | None = None
    gpu_authorized: bool = False


@dataclass(frozen=True)
class CostEstimate:
    billable_seconds: float
    gpu_usd: float
    cpu_usd: float
    memory_usd: float
    storage_usd: float
    network_usd: float
    total_usd: float
    pricing_retrieved_date: str
    pricing_source_url: str
    notes: str
