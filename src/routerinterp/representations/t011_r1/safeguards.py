"""Cloud-side runtime, expenditure, and termination safeguards for T011-R1."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from routerinterp.representations.t011_r1.checkpoints import stop_flag_path
from routerinterp.representations.t011_r1.spec import (
    MODAL_COORDINATOR_CPU_CORES,
    MODAL_COORDINATOR_MEMORY_GIB,
    MODAL_PLANNING_CEILING_USD,
    MODAL_WORKER_CPU_CORES,
    MODAL_WORKER_MEMORY_GIB,
    SELECTED_MODAL_CORES,
)
from routerinterp.representations.t011_r1.volume_store import (
    run_commit_hooks,
    volume_controls_dir,
)


class SafeguardStop(RuntimeError):
    """Raised when cloud-side spend/runtime/stop controls fire."""


@dataclass(frozen=True)
class SafeguardConfig:
    ceiling_usd: float = MODAL_PLANNING_CEILING_USD
    already_spent_usd: float = 0.0
    max_runtime_seconds: float = 86400.0
    cpu_usd_per_core_per_sec: float = 0.0000131
    memory_usd_per_gib_per_sec: float = 0.00000222
    worker_cores: float = SELECTED_MODAL_CORES * MODAL_WORKER_CPU_CORES
    worker_memory_gib: float = SELECTED_MODAL_CORES * MODAL_WORKER_MEMORY_GIB
    coordinator_cores: float = MODAL_COORDINATOR_CPU_CORES
    coordinator_memory_gib: float = MODAL_COORDINATOR_MEMORY_GIB


def _rate_usd_per_sec(cfg: SafeguardConfig) -> float:
    cpu = (cfg.worker_cores + cfg.coordinator_cores) * cfg.cpu_usd_per_core_per_sec
    mem = (
        cfg.worker_memory_gib + cfg.coordinator_memory_gib
    ) * cfg.memory_usd_per_gib_per_sec
    # Serial phases dominate wall time; use coordinator-only burn as floor and
    # full allocation as conservative ceiling for estimate updates.
    return cpu + mem


def estimate_spent_usd(cfg: SafeguardConfig, *, elapsed_seconds: float) -> float:
    # Conservative: charge full requested worker+coordinator allocation for
    # elapsed wall time (upper bound vs actual burst occupancy).
    return cfg.already_spent_usd + elapsed_seconds * _rate_usd_per_sec(cfg)


class CloudSafeguards:
    def __init__(self, root: Path, cfg: SafeguardConfig | None = None) -> None:
        self.root = root
        self.cfg = cfg or SafeguardConfig()
        self.started = time.perf_counter()
        self.controls = volume_controls_dir(root)
        self.controls.mkdir(parents=True, exist_ok=True)
        deadline = self.started + self.cfg.max_runtime_seconds
        self._write(
            "safeguards.json",
            {
                "ceiling_usd": self.cfg.ceiling_usd,
                "already_spent_usd": self.cfg.already_spent_usd,
                "max_runtime_seconds": self.cfg.max_runtime_seconds,
                "deadline_monotonic": deadline,
                "rate_usd_per_sec_full_allocation": _rate_usd_per_sec(self.cfg),
            },
        )

    def _write(self, name: str, payload: dict[str, Any]) -> None:
        path = self.controls / name
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        run_commit_hooks()

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def projected_spent(self) -> float:
        return estimate_spent_usd(self.cfg, elapsed_seconds=self.elapsed())

    def check(self, *, stage: str) -> dict[str, Any]:
        elapsed = self.elapsed()
        spent = self.projected_spent()
        report = {
            "stage": stage,
            "elapsed_seconds": elapsed,
            "projected_spent_usd": spent,
            "ceiling_usd": self.cfg.ceiling_usd,
            "stop_flag": stop_flag_path(self.root).is_file(),
        }
        self._write("spent_estimate.json", report)
        if stop_flag_path(self.root).is_file():
            raise SafeguardStop(f"stop flag present at stage={stage}")
        if elapsed > self.cfg.max_runtime_seconds:
            raise SafeguardStop(
                f"max runtime exceeded at stage={stage}: {elapsed:.1f}s"
            )
        if spent > self.cfg.ceiling_usd:
            raise SafeguardStop(
                f"planning ceiling exceeded at stage={stage}: "
                f"${spent:.4f} > ${self.cfg.ceiling_usd:.2f}"
            )
        return report
