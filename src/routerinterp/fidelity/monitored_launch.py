"""Restore independent detached campaign monitoring for paid launches (T005-S2-F).

T005-S2-E relied on in-process AggregateWatchdog only. Subsequent paid execution
must start ``campaign_monitor.start_detached`` before remote work so heartbeats,
deadlines, and Modal cancellation survive the agent shell.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.campaign_monitor import (
    default_operation_limits,
    start_detached,
)
from routerinterp.models.numerical_estimate import (
    NUMERICAL_RUN_ID,
    l40s_numerical_spec,
    numerical_cost_plan,
)
from routerinterp.models.s0_estimate import watchdog_seconds_for_spec


def numerical_monitor_limits() -> dict[str, float]:
    """Deadlines including the numerical-fidelity operation."""
    limits = dict(default_operation_limits())
    numerical_watchdog = float(watchdog_seconds_for_spec(l40s_numerical_spec()))
    limits["numerical_fidelity"] = numerical_watchdog
    limits["independent_numerical_fidelity"] = numerical_watchdog
    return limits


def monitored_launch_protocol() -> dict[str, Any]:
    """Contract for subsequent paid numerical execution under ≤$2 proposed auth."""
    plan = numerical_cost_plan()
    limits = numerical_monitor_limits()
    return {
        "task_id": "T005-S2-F-MONITOR",
        "run_id": NUMERICAL_RUN_ID,
        "restored_independent_monitor": True,
        "s2e_gap": {
            "detail": (
                "T005-S2-E used AggregateWatchdog stages only; detached "
                "campaign_monitor was not started"
            ),
            "remediation": "start_detached before app.run / remote job",
        },
        "required_steps": [
            "Resolve runtime_dir and final_dir via Path.resolve()",
            "start_detached(runtime_dir=..., final_dir=...)",
            "Write inflight JSON with operation + app_id under runtime_dir",
            "On completion write monitor_stop and promote termination evidence",
            "Do not rely solely on AggregateWatchdog for cancellation visibility",
        ],
        "start_detached_api": "routerinterp.execution.campaign_monitor.start_detached",
        "operation_limits_seconds": limits,
        "cost_plan": plan,
        "ok": True,
    }


def start_numerical_monitor(
    *,
    runtime_dir: Path,
    final_dir: Path,
    poll_seconds: float = 5.0,
    heartbeat_seconds: float = 30.0,
) -> dict[str, Any]:
    """Start the restored detached monitor for a numerical-fidelity campaign."""
    runtime_dir = runtime_dir.expanduser().resolve()
    final_dir = final_dir.expanduser().resolve()
    final_dir.mkdir(parents=True, exist_ok=True)
    meta = start_detached(
        runtime_dir=runtime_dir,
        final_dir=final_dir,
        poll_seconds=poll_seconds,
        heartbeat_seconds=heartbeat_seconds,
    )
    # Persist limits used for this campaign (monitor process reads defaults;
    # evidence records the intended numerical deadlines).
    limits_path = final_dir / "monitor_limits.json"
    limits_path.write_text(
        json.dumps(numerical_monitor_limits(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        **meta,
        "operation": "numerical_fidelity",
        "limits_path": str(limits_path),
        "protocol": monitored_launch_protocol(),
    }


def stop_numerical_monitor(final_dir: Path) -> Path:
    """Signal the detached monitor to exit."""
    final_dir = final_dir.expanduser().resolve()
    stop = final_dir / "monitor_stop"
    stop.write_text("stop\n", encoding="utf-8")
    return stop
