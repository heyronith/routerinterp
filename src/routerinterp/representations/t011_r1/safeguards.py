"""Cloud-side runtime, expenditure, and termination safeguards for T011-R1."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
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
    """Cumulative ceiling accounting; already_spent is historical actual only."""

    ceiling_usd: float = MODAL_PLANNING_CEILING_USD
    already_spent_usd: float = 0.0
    max_runtime_seconds: float = 86400.0
    cpu_usd_per_core_per_sec: float = 0.0000131
    memory_usd_per_gib_per_sec: float = 0.00000222
    max_worker_cores: float = SELECTED_MODAL_CORES * MODAL_WORKER_CPU_CORES
    worker_memory_gib_per_core: float = MODAL_WORKER_MEMORY_GIB
    coordinator_cores: float = MODAL_COORDINATOR_CPU_CORES
    coordinator_memory_gib: float = MODAL_COORDINATOR_MEMORY_GIB
    startup_overhead_seconds: float = 60.0
    scaledown_overhead_seconds: float = 10.0


def rate_usd_per_sec(
    cfg: SafeguardConfig,
    *,
    n_workers: float,
) -> float:
    """Bill coordinator always; workers only while allocated."""
    workers = max(0.0, float(n_workers))
    if workers > cfg.max_worker_cores:
        workers = cfg.max_worker_cores
    cpu_cores = cfg.coordinator_cores + workers * MODAL_WORKER_CPU_CORES
    memory_gib = (
        cfg.coordinator_memory_gib + workers * cfg.worker_memory_gib_per_core
    )
    return (
        cpu_cores * cfg.cpu_usd_per_core_per_sec
        + memory_gib * cfg.memory_usd_per_gib_per_sec
    )


def estimate_phase_usd(
    cfg: SafeguardConfig,
    *,
    duration_seconds: float,
    n_workers: float,
) -> float:
    return max(0.0, float(duration_seconds)) * rate_usd_per_sec(
        cfg, n_workers=n_workers
    )


@dataclass
class CloudSafeguards:
    """Phase-aware spend tracker.

    Historical ``already_spent_usd`` is never re-accrued into phase totals.
    Projected total = already_spent + this_run_accrual (+ active phase partial).
    Compared against the cumulative planning ceiling (default $30).
    """

    root: Path
    cfg: SafeguardConfig = field(default_factory=SafeguardConfig)
    started: float = field(default_factory=time.perf_counter)
    run_accrued_usd: float = 0.0
    phase_name: str = "startup"
    phase_workers: float = 0.0
    phase_started: float = field(default_factory=time.perf_counter)
    phase_log: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.controls = volume_controls_dir(self.root)
        self.controls.mkdir(parents=True, exist_ok=True)
        # Charge conservative startup overhead at coordinator-only rate once.
        overhead = estimate_phase_usd(
            self.cfg,
            duration_seconds=self.cfg.startup_overhead_seconds,
            n_workers=0.0,
        )
        self.run_accrued_usd += overhead
        self.phase_log.append(
            {
                "phase": "startup_overhead",
                "n_workers": 0.0,
                "duration_seconds": self.cfg.startup_overhead_seconds,
                "usd": overhead,
            }
        )
        self.phase_name = "serial"
        self.phase_workers = 0.0
        self.phase_started = time.perf_counter()
        self._write(
            "safeguards.json",
            {
                "ceiling_usd": self.cfg.ceiling_usd,
                "already_spent_usd": self.cfg.already_spent_usd,
                "max_runtime_seconds": self.cfg.max_runtime_seconds,
                "accounting": "phase_aware_workers_plus_coordinator",
                "startup_overhead_seconds": self.cfg.startup_overhead_seconds,
                "scaledown_overhead_seconds": self.cfg.scaledown_overhead_seconds,
                "serial_rate_usd_per_sec": rate_usd_per_sec(self.cfg, n_workers=0.0),
                "full_wave_rate_usd_per_sec": rate_usd_per_sec(
                    self.cfg, n_workers=self.cfg.max_worker_cores
                ),
                "double_count_historical": False,
            },
        )

    def _write(self, name: str, payload: dict[str, Any]) -> None:
        path = self.controls / name
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        run_commit_hooks()

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def _flush_phase(self) -> None:
        now = time.perf_counter()
        duration = now - self.phase_started
        if duration <= 0:
            self.phase_started = now
            return
        usd = estimate_phase_usd(
            self.cfg,
            duration_seconds=duration,
            n_workers=self.phase_workers,
        )
        self.run_accrued_usd += usd
        self.phase_log.append(
            {
                "phase": self.phase_name,
                "n_workers": self.phase_workers,
                "duration_seconds": duration,
                "usd": usd,
            }
        )
        self.phase_started = now

    def begin_phase(self, name: str, *, n_workers: float = 0.0) -> None:
        self._flush_phase()
        # Conservative scaledown charge when leaving a worker wave.
        if self.phase_workers > 0 and n_workers == 0:
            scaledown = estimate_phase_usd(
                self.cfg,
                duration_seconds=self.cfg.scaledown_overhead_seconds,
                n_workers=self.phase_workers,
            )
            self.run_accrued_usd += scaledown
            self.phase_log.append(
                {
                    "phase": "scaledown_overhead",
                    "n_workers": self.phase_workers,
                    "duration_seconds": self.cfg.scaledown_overhead_seconds,
                    "usd": scaledown,
                }
            )
        self.phase_name = name
        self.phase_workers = max(0.0, float(n_workers))
        self.phase_started = time.perf_counter()

    def this_run_usd(self) -> float:
        # Include active phase partial without mutating the log.
        partial = estimate_phase_usd(
            self.cfg,
            duration_seconds=max(0.0, time.perf_counter() - self.phase_started),
            n_workers=self.phase_workers,
        )
        return self.run_accrued_usd + partial

    def projected_spent(self) -> float:
        """Cumulative: historical actual + this-run phase accrual only."""
        return float(self.cfg.already_spent_usd) + self.this_run_usd()

    def remaining_headroom_usd(self) -> float:
        return float(self.cfg.ceiling_usd) - self.projected_spent()

    @staticmethod
    def is_permutation_map_stage(stage: str) -> bool:
        """True for exact or dotted permutation-map stage names.

        Historical bug: only ``*.permutation_map`` was recognized, so the
        coordinator stage ``permutation_map`` immediately fell through to the
        serial transition and zeroed worker burn mid-map.
        """
        return stage == "permutation_map" or stage.endswith(".permutation_map")

    def check(self, *, stage: str) -> dict[str, Any]:
        # Default stage transitions stay on serial (coordinator-only) burn.
        if self.is_permutation_map_stage(stage):
            pass  # caller should begin_phase explicitly
        elif self.phase_workers != 0:
            self.begin_phase(stage or "serial", n_workers=0.0)
        elapsed = self.elapsed()
        this_run = self.this_run_usd()
        spent = self.projected_spent()
        report = {
            "stage": stage,
            "elapsed_seconds": elapsed,
            "already_spent_usd": self.cfg.already_spent_usd,
            "this_run_accrued_usd": this_run,
            "projected_spent_usd": spent,
            "ceiling_usd": self.cfg.ceiling_usd,
            "remaining_headroom_usd": self.cfg.ceiling_usd - spent,
            "phase": self.phase_name,
            "phase_workers": self.phase_workers,
            "stop_flag": stop_flag_path(self.root).is_file(),
            "double_count_historical": False,
        }
        self._write("spent_estimate.json", report)
        self._write(
            "phase_log.json",
            {"phases": list(self.phase_log), "run_accrued_usd": self.run_accrued_usd},
        )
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
