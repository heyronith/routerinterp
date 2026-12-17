"""Independent detached campaign monitoring for numerical fidelity (T005-S2-F-R1).

Requires monitor heartbeats and verified Modal termination evidence for any
subsequent paid execution. AggregateWatchdog alone is insufficient.
"""

from __future__ import annotations

import json
import time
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
        "task_id": "T005-S2-F-R1-MONITOR",
        "run_id": NUMERICAL_RUN_ID,
        "restored_independent_monitor": True,
        "require_heartbeats": True,
        "require_verified_termination": True,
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
            "Write inflight JSON with operation=numerical_fidelity + app_id",
            "Confirm monitor_state.json records >=1 heartbeat before remote done",
            "On completion: stop monitor; verify termination STOPPED/DISABLED",
            "Promote termination_evidence with app_id match",
            "Do not rely solely on AggregateWatchdog for cancellation visibility",
        ],
        "acceptance_gates": {
            "heartbeat_events_min": 1,
            "termination_states": ["STOPPED", "DISABLED"],
            "termination_verified": True,
            "app_id_matched": True,
        },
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
    limits: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Start the restored detached monitor for a numerical-fidelity campaign."""
    runtime_dir = runtime_dir.expanduser().resolve()
    final_dir = final_dir.expanduser().resolve()
    final_dir.mkdir(parents=True, exist_ok=True)
    resolved_limits = dict(
        numerical_monitor_limits() if limits is None else limits
    )
    limits_path = final_dir / "monitor_limits.json"
    limits_path.write_text(
        json.dumps(resolved_limits, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    meta = start_detached(
        runtime_dir=runtime_dir,
        final_dir=final_dir,
        poll_seconds=poll_seconds,
        heartbeat_seconds=heartbeat_seconds,
        limits=resolved_limits,
    )
    return {
        **meta,
        "operation": "numerical_fidelity",
        "limits_path": str(limits_path),
        "limits_passed_to_subprocess": True,
        "protocol": monitored_launch_protocol(),
    }


def stop_numerical_monitor(final_dir: Path) -> Path:
    """Signal the detached monitor to exit."""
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
    """Poll monitor_state.json until heartbeats appear or timeout."""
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


def verify_termination_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Require verified terminal Modal state with matching app_id."""
    state = str(evidence.get("state") or evidence.get("status") or "").upper()
    verified = bool(evidence.get("verified") or evidence.get("terminal_verified"))
    app_id = evidence.get("app_id")
    evidence_id = evidence.get("evidence_app_id", app_id)
    matched = (
        isinstance(app_id, str)
        and app_id.startswith("ap-")
        and str(evidence_id) == str(app_id)
    )
    ok = verified and state in {"STOPPED", "DISABLED"} and matched
    return {
        "ok": ok,
        "state": state,
        "verified": verified,
        "app_id_matched": matched,
        "app_id": app_id,
        "require_verified_termination": True,
    }


def local_monitor_heartbeat_smoke(tmp_dir: Path) -> dict[str, Any]:
    """Start monitor, write inflight, require heartbeat, stop."""
    runtime = (tmp_dir / "runtime").resolve()
    final = (tmp_dir / "final").resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    final.mkdir(parents=True, exist_ok=True)
    meta = start_numerical_monitor(
        runtime_dir=runtime,
        final_dir=final,
        poll_seconds=0.2,
        heartbeat_seconds=0.3,
    )
    inflight = {
        "status": "inflight",
        "operation": "numerical_fidelity",
        "app_id": "ap-LOCALTESTMONITOR0001",
        "run_id": NUMERICAL_RUN_ID,
    }
    (runtime / "t005s2f_numerical_fidelity_inflight.json").write_text(
        json.dumps(inflight, indent=2) + "\n", encoding="utf-8"
    )
    hb = wait_for_monitor_heartbeats(final, min_heartbeats=1, timeout_seconds=8.0)
    stop_numerical_monitor(final)
    time.sleep(0.5)
    return {
        "ok": bool(hb.get("ok")),
        "monitor_launch": meta,
        "heartbeats": hb,
        "require_heartbeats": True,
        "require_verified_termination": True,
    }
