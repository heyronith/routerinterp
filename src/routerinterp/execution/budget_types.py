"""Shared execution types (no I/O)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class PreflightError(ValueError):
    """Remote submission is blocked."""


_ROOT_MARKERS = (
    Path("configs") / "dataset_qc.toml",
    Path("configs") / "model.toml",
    Path("pyproject.toml"),
)


def _is_repository_root(path: Path) -> bool:
    return all((path / marker).is_file() for marker in _ROOT_MARKERS)


def repo_root() -> Path:
    """Resolve the repository root from env, then by required config files.

    Local checkouts place this module under ``src/routerinterp``. Remote Modal
    overlays place the package under ``/root/routerinterp``. A fixed parent
    offset is therefore not a valid remote layout. Missing required configs
    fail closed; default configurations are not substituted.
    """
    env = os.environ.get("ROUTERINTERP_ROOT")
    if env:
        root = Path(env)
        if not _is_repository_root(root):
            raise FileNotFoundError(
                "ROUTERINTERP_ROOT does not contain required repository configs: "
                f"{root}"
            )
        return root
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if _is_repository_root(candidate):
            return candidate
    raise FileNotFoundError(
        "repository root with required configs was not found from "
        f"{here}"
    )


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
    # Modal single-use containers (formerly max_inputs=1). Ensures each input
    # gets a fresh container/process — required for independent session lifecycles.
    single_use_containers: bool = False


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
