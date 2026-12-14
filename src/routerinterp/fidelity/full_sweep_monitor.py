"""Independent monitor contract for T005-S2-H full behavioral sweeps."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from routerinterp.execution.campaign_monitor import (
    default_operation_limits,
    start_detached,
)
from routerinterp.models.full_sweep_estimate import (
    ARC_RUN_ID,
    HS_RUN_ID,
    arc_easy_full_cost_plan,
    hellaswag_full_cost_plan,
)


def full_sweep_monitor_limits() -> dict[str, float]:
    return dict(default_operation_limits())


def full_sweep_monitor_protocol() -> dict[str, Any]:
    limits = full_sweep_monitor_limits()
    hs = hellaswag_full_cost_plan()
    arc = arc_easy_full_cost_plan()
    return {
        "task_id": "T005-S2-H-MONITOR",
        "restored_independent_monitor": True,
        "require_heartbeats": True,
        "require_verified_termination": True,
        "require_complete_dataset_coverage": True,
        "s2g_lifecycle_mirrored": True,
        "operations": {
            "hellaswag_full": {
                "run_id": HS_RUN_ID,
                "deadline_seconds": limits["hellaswag_full"],
                "aligned_with_aggregate_watchdog": (
                    abs(
                        float(limits["hellaswag_full"])
                        - float(hs["aggregate_watchdog_seconds"])
                    )
                    < 1e-9
                ),
            },
            "arc_easy_paired_full": {
                "run_id": ARC_RUN_ID,
                "deadline_seconds": limits["arc_easy_paired_full"],
                "aligned_with_aggregate_watchdog": (
                    abs(
                        float(limits["arc_easy_paired_full"])
                        - float(arc["aggregate_watchdog_seconds"])
                    )
                    < 1e-9
                ),
            },
        },
        "acceptance_gates": {
            "heartbeat_events_min": 1,
            "termination_states": ["STOPPED", "DISABLED"],
            "termination_verified": True,
            "app_id_matched": True,
            "complete_dataset_coverage": True,
            "finite_scores": True,
            "paired_arc_alignment": True,
        },
        "start_detached_api": "routerinterp.execution.campaign_monitor.start_detached",
        "operation_limits_seconds": {
            "hellaswag_full": limits["hellaswag_full"],
            "arc_easy_paired_full": limits["arc_easy_paired_full"],
            "hellaswag": limits["hellaswag"],
            "arc_easy": limits["arc_easy"],
        },
        "ok": True,
    }


def start_full_sweep_monitor(
    *,
    runtime_dir: Path,
    final_dir: Path,
    operation: str,
    poll_seconds: float = 5.0,
    heartbeat_seconds: float = 15.0,
) -> dict[str, Any]:
    """Start detached campaign monitor for a full-benchmark launch."""
    runtime_dir = runtime_dir.expanduser().resolve()
    final_dir = final_dir.expanduser().resolve()
    final_dir.mkdir(parents=True, exist_ok=True)
    meta = start_detached(
        runtime_dir=runtime_dir,
        final_dir=final_dir,
        poll_seconds=poll_seconds,
        heartbeat_seconds=heartbeat_seconds,
    )
    limits_path = final_dir / "monitor_limits.json"
    limits_path.write_text(
        json.dumps(full_sweep_monitor_limits(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        **meta,
        "operation": operation,
        "limits_path": str(limits_path),
        "protocol": full_sweep_monitor_protocol(),
    }


def stop_full_sweep_monitor(final_dir: Path) -> Path:
    final_dir = final_dir.expanduser().resolve()
    stop = final_dir / "monitor_stop"
    stop.write_text("stop\n", encoding="utf-8")
    return stop


def wait_for_monitor_heartbeats(
    final_dir: Path,
    *,
    min_heartbeats: int = 1,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    final_dir = final_dir.expanduser().resolve()
    state_path = final_dir / "monitor_state.json"
    deadline = time.time() + timeout_seconds
    last: dict[str, Any] = {}
    while time.time() < deadline:
        if state_path.is_file():
            last = json.loads(state_path.read_text(encoding="utf-8"))
            beats = list(last.get("heartbeats") or [])
            events = list(last.get("events") or [])
            hb_events = [e for e in events if e.get("type") == "heartbeat"]
            n = max(len(beats), len(hb_events))
            if n >= min_heartbeats:
                return {
                    "ok": True,
                    "heartbeats": n,
                    "state_path": str(state_path),
                    "require_heartbeats": True,
                }
        time.sleep(0.2)
    return {
        "ok": False,
        "heartbeats": len(last.get("heartbeats") or []),
        "state_path": str(state_path),
        "error": "heartbeat_timeout",
        "require_heartbeats": True,
    }
