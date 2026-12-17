"""Independent campaign monitor (T005-S2-B-R1).

Diagnoses empty T005-S1 monitor event records and provides a corrected monitor
with:
1. Resolved record directories (macOS ``/tmp`` → ``/private/tmp``).
2. Structured events (not only log lines).
3. Detached process survival via ``start_detached``.
4. Deadline enforcement per operation.
5. Modal cancellation + terminal-state verification on deadline breach.
6. Heartbeat records.

Does not rewrite historical ``execution_records/t005s1/`` or ``t005s2b/`` artifacts.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def diagnose_t005s1_monitor(
    *,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Explain why T005-S1 ``monitor_state.json`` events stayed empty."""
    root = evidence_dir or Path("execution_records/t005s1")
    log_path = root / "monitor.log"
    state_path = root / "monitor_state.json"
    stdout_path = root / "monitor.stdout"
    log_text = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {}
    )
    stdout = stdout_path.read_text(encoding="utf-8") if stdout_path.is_file() else ""
    findings = [
        {
            "id": "events_never_appended",
            "severity": "critical",
            "detail": (
                "monitor_state.json initializes events=[] but the S1 script "
                "never appended to state['events']; only print/log lines were used"
            ),
        },
        {
            "id": "process_died_after_start",
            "severity": "critical",
            "detail": (
                "monitor.log / monitor.stdout contain only monitor_start and "
                "never monitor_stop or inflight_seen, indicating the background "
                "monitor process exited (or was reaped by the parent agent "
                "shell) before observing runtime inflight records"
            ),
        },
        {
            "id": "cli_app_info_unavailable",
            "severity": "major",
            "detail": (
                "S1 monitor called `modal app info --json`, which is not a "
                "valid Modal CLI command in the installed CLI; cancellation "
                "verification must use App.lookup(...).info() or app list"
            ),
        },
        {
            "id": "path_resolve_risk",
            "severity": "advisory",
            "detail": (
                "Record dirs were set under /tmp/...; macOS resolves to "
                "/private/tmp/.... Glob usually still works via symlink, but "
                "monitors must Path.resolve() both runtime and final dirs"
            ),
        },
    ]
    return {
        "task": "T005-S1-monitor-diagnosis",
        "evidence_dir": str(root),
        "log_lines": [ln for ln in log_text.splitlines() if ln.strip()],
        "stdout_lines": [ln for ln in stdout.splitlines() if ln.strip()],
        "state": state,
        "events_empty": list(state.get("events") or []) == [],
        "seen_app_ids_empty": dict(state.get("seen_app_ids") or {}) == {},
        "findings": findings,
        "remediation": [
            "Use routerinterp.execution.campaign_monitor for future campaigns",
            "Launch with start_detached so the monitor outlives the agent shell",
            "Append structured events on every inflight/app_id/termination sighting",
            "Resolve record directories before globbing",
            "Emit heartbeats; enforce deadlines; verify cancellations",
            "Do not rewrite historical t005s1 artifact bytes (preserve hashes)",
        ],
        "historical_artifacts_preserved": True,
    }


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _append_event(state: dict[str, Any], event: dict[str, Any]) -> None:
    events = state.setdefault("events", [])
    assert isinstance(events, list)
    body = dict(event)
    body.setdefault("at_utc", _utc_now())
    events.append(body)


def default_operation_limits() -> dict[str, float]:
    """Per-operation monitor deadlines (seconds).

    Behavioral-pilot deadlines align with the aggregate watchdog for the
    T005-S2-D L40S ResourceSpec (billable_seconds = max_runtime + overhead +
    scaledown). Full HellaSwag/ARC sweeps remain separately gated and longer.
    Numerical-fidelity (T005-S2-F) uses the same envelope shape as the pilot.
    """
    from routerinterp.models.full_sweep_estimate import (
        l40s_arc_easy_full_spec,
        l40s_hellaswag_full_spec,
    )
    from routerinterp.models.numerical_estimate import l40s_numerical_spec
    from routerinterp.models.pilot_estimate import l40s_pilot_spec
    from routerinterp.models.s0_estimate import watchdog_seconds_for_spec
    from routerinterp.validation.t008_estimate import l40s_t008_spec

    pilot_watchdog = float(watchdog_seconds_for_spec(l40s_pilot_spec()))
    numerical_watchdog = float(watchdog_seconds_for_spec(l40s_numerical_spec()))
    hs_full_watchdog = float(watchdog_seconds_for_spec(l40s_hellaswag_full_spec()))
    arc_full_watchdog = float(watchdog_seconds_for_spec(l40s_arc_easy_full_spec()))
    t008_watchdog = float(watchdog_seconds_for_spec(l40s_t008_spec()))
    return {
        "image_create": 780.0,
        "volume_create": 180.0,
        "checkpoint_download": 2520.0,
        "l40s_smoke": 1200.0,
        "throughput_calibration": 1800.0,
        # T005-S2-D diagnostic pilots — aligned to aggregate watchdog.
        "behavioral_pilot": pilot_watchdog,
        "hellaswag_n100": pilot_watchdog,
        "arc_easy_n100": pilot_watchdog,
        # T005-S2-F independent numerical fidelity (detached monitor restored).
        "numerical_fidelity": numerical_watchdog,
        "independent_numerical_fidelity": numerical_watchdog,
        # T005-S2-H full behavioral sweeps (proposed; separate authorizations).
        "hellaswag": hs_full_watchdog,
        "hellaswag_full": hs_full_watchdog,
        "arc_easy": arc_full_watchdog,
        "arc_easy_paired_full": arc_full_watchdog,
        # T008 instrumentation validation (independent detached watchdog).
        "t008_instrumentation_validation": t008_watchdog,
        "instrumentation_validation": t008_watchdog,
        # T010 smoke extraction: 600s runtime + 300s startup + 10s scaledown.
        "t010_pretrained_extraction_smoke": 910.0,
        "pretrained_extraction_smoke": 910.0,
    }


def default_modal_cancel_and_verify(app_id: str) -> dict[str, Any]:
    """Stop the Modal app by id and verify a terminal lifecycle state."""
    from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id

    result = stop_and_verify_by_app_id(app_id)
    state = str(result.get("state") or "").upper()
    terminal = bool(result.get("verified")) and state in {
        "STOPPED",
        "DISABLED",
    }
    return {
        **result,
        "status": state.lower() if state else str(result.get("error") or "unknown"),
        "cancelled": terminal,
        "terminal_verified": terminal,
    }


def verify_cancellation(
    *,
    app_id: str,
    operation: str,
    lookup: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify terminal cancellation state for ``app_id``.

    Prefer injecting ``cancel_fn`` into ``run_monitor_loop`` so deadline breaches
    actually stop the Modal app. ``lookup`` remains for read-only status checks.
    """
    if lookup is None:
        info = default_modal_cancel_and_verify(app_id)
    else:
        info = lookup(app_id)
    status = str(info.get("status") or info.get("state") or "unknown").lower()
    cancelled = bool(info.get("cancelled")) or status in {
        "cancelled",
        "canceled",
        "stopped",
        "stopped_by_user",
        "disabled",
    }
    terminal = bool(info.get("terminal_verified", info.get("verified", cancelled)))
    return {
        "operation": operation,
        "app_id": app_id,
        "status": status,
        "cancelled": cancelled,
        "terminal_verified": terminal,
        "verified_at_utc": _utc_now(),
        "raw": info,
    }


def cancel_on_deadline(
    *,
    app_id: str,
    operation: str,
    cancel_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute Modal cancellation then verify terminal state."""
    stopper = cancel_fn or default_modal_cancel_and_verify
    result = stopper(app_id)
    status = str(result.get("status") or result.get("state") or "unknown").lower()
    terminal = bool(
        result.get("terminal_verified", result.get("verified", result.get("cancelled")))
    )
    return {
        "operation": operation,
        "app_id": app_id,
        "status": status,
        "cancelled": bool(result.get("cancelled", terminal)),
        "terminal_verified": terminal,
        "verified_at_utc": _utc_now(),
        "method": result.get("method"),
        "raw": result,
    }


def run_monitor_loop(
    *,
    runtime_dir: Path,
    final_dir: Path,
    stop_path: Path,
    state_path: Path,
    log_path: Path,
    poll_seconds: float = 5.0,
    heartbeat_seconds: float = 30.0,
    limits: dict[str, float] | None = None,
    cancel_lookup: Callable[[str], dict[str, Any]] | None = None,
    cancel_fn: Callable[[str], dict[str, Any]] | None = None,
    inflight_glob: str = "*_inflight.json",
) -> None:
    """Foreground monitor loop with heartbeats, deadlines, and Modal cancel."""
    runtime_dir = runtime_dir.expanduser().resolve()
    final_dir = final_dir.expanduser().resolve()
    stop_path = stop_path.expanduser().resolve()
    state_path = state_path.expanduser().resolve()
    log_path = log_path.expanduser().resolve()
    limits = limits or default_operation_limits()
    state: dict[str, Any] = {
        "seen_app_ids": {},
        "cancellations": [],
        "deadline_breaches": [],
        "heartbeats": [],
        "events": [],
        "runtime_dir": str(runtime_dir),
        "final_dir": str(final_dir),
        "limits": dict(limits),
    }
    started: dict[str, float] = {}
    last_heartbeat = 0.0

    def log(msg: str) -> None:
        line = f"{_utc_now()} {msg}"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def write_state() -> None:
        state_path.write_text(
            json.dumps(state, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )

    log("monitor_start")
    _append_event(state, {"type": "monitor_start"})
    write_state()
    while not stop_path.exists():
        now = time.time()
        if now - last_heartbeat >= heartbeat_seconds:
            beat = {
                "type": "heartbeat",
                "at_utc": _utc_now(),
                "inflight_ops": sorted(started.keys()),
                "seen_app_ids": dict(state["seen_app_ids"]),
            }
            state["heartbeats"].append(beat)
            _append_event(state, beat)
            log(f"heartbeat inflight={sorted(started.keys())}")
            last_heartbeat = now

        for path in sorted(runtime_dir.glob(inflight_glob)):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            op = str(data.get("operation") or path.name)
            app_id = data.get("app_id")
            if op not in started:
                started[op] = time.time()
                _append_event(
                    state,
                    {"type": "inflight_seen", "operation": op, "app_id": app_id},
                )
                log(f"inflight_seen op={op} app_id={app_id}")
            if (
                isinstance(app_id, str)
                and app_id.startswith("ap-")
                and state["seen_app_ids"].get(op) != app_id
            ):
                state["seen_app_ids"][op] = app_id
                _append_event(
                    state,
                    {
                        "type": "app_id_captured",
                        "operation": op,
                        "app_id": app_id,
                    },
                )
                log(f"app_id_captured op={op} app_id={app_id}")

            limit = limits.get(op)
            if limit is None:
                # Allow prefix match (e.g. hellaswag_n100 → hellaswag).
                for key, value in limits.items():
                    if op.startswith(key):
                        limit = value
                        break
            if limit is not None and op in started:
                elapsed = time.time() - started[op]
                if elapsed > float(limit):
                    breach = {
                        "type": "deadline_breach",
                        "operation": op,
                        "app_id": app_id,
                        "elapsed_seconds": elapsed,
                        "limit_seconds": float(limit),
                    }
                    if not any(
                        b.get("operation") == op and b.get("type") == "deadline_breach"
                        for b in state["deadline_breaches"]
                    ):
                        state["deadline_breaches"].append(breach)
                        _append_event(state, breach)
                        log(
                            f"deadline_breach op={op} elapsed={elapsed:.1f} "
                            f"limit={limit}"
                        )
                        if isinstance(app_id, str) and app_id.startswith("ap-"):
                            if cancel_fn is not None or cancel_lookup is None:
                                cancel = cancel_on_deadline(
                                    app_id=app_id,
                                    operation=op,
                                    cancel_fn=cancel_fn,
                                )
                            else:
                                cancel = verify_cancellation(
                                    app_id=app_id,
                                    operation=op,
                                    lookup=cancel_lookup,
                                )
                            state["cancellations"].append(cancel)
                            _append_event(
                                state,
                                {
                                    "type": "cancellation_verification",
                                    **cancel,
                                },
                            )
                            log(
                                f"cancellation_verification op={op} "
                                f"cancelled={cancel['cancelled']} "
                                f"terminal={cancel.get('terminal_verified')} "
                                f"status={cancel['status']}"
                            )

        write_state()
        time.sleep(poll_seconds)
    _append_event(state, {"type": "monitor_stop"})
    write_state()
    log("monitor_stop")


def start_detached(
    *,
    runtime_dir: Path,
    final_dir: Path,
    poll_seconds: float = 5.0,
    heartbeat_seconds: float = 30.0,
    limits: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Start the monitor in a new session so agent shells cannot reap it.

    ``limits`` is serialized into the subprocess command before launch. A
    configuration file written after ``Popen`` cannot change the live loop.
    """
    runtime_dir = runtime_dir.expanduser().resolve()
    final_dir = final_dir.expanduser().resolve()
    final_dir.mkdir(parents=True, exist_ok=True)
    stop_path = final_dir / "monitor_stop"
    if stop_path.exists():
        stop_path.unlink()
    resolved_limits = {
        str(key): float(value)
        for key, value in dict(
            default_operation_limits() if limits is None else limits
        ).items()
    }
    limits_json = json.dumps(resolved_limits, sort_keys=True)
    (final_dir / "monitor_limits.json").write_text(
        json.dumps(resolved_limits, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["ROUTERINTERP_S0_RUNTIME_DIR"] = str(runtime_dir)
    env["ROUTERINTERP_S0_FINAL_RECORDS_DIR"] = str(final_dir)
    import sys

    cmd = [
        sys.executable,
        "-c",
        (
            "import json; "
            "from pathlib import Path; "
            "from routerinterp.execution.campaign_monitor import run_monitor_loop; "
            "run_monitor_loop("
            f"runtime_dir=Path({str(runtime_dir)!r}), "
            f"final_dir=Path({str(final_dir)!r}), "
            f"stop_path=Path({str(stop_path)!r}), "
            f"state_path=Path({str(final_dir / 'monitor_state.json')!r}), "
            f"log_path=Path({str(final_dir / 'monitor.log')!r}), "
            f"poll_seconds={poll_seconds!r}, "
            f"heartbeat_seconds={heartbeat_seconds!r}, "
            f"limits=json.loads({limits_json!r})"
            ")"
        ),
    ]
    proc = subprocess.Popen(  # noqa: S603 — fixed local monitor entry
        cmd,
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    meta = {
        "pid": proc.pid,
        "runtime_dir": str(runtime_dir),
        "final_dir": str(final_dir),
        "stop_path": str(stop_path),
        "detached": True,
        "heartbeat_seconds": heartbeat_seconds,
        "poll_seconds": poll_seconds,
        "limits": resolved_limits,
        "limits_passed_to_subprocess": True,
    }
    (final_dir / "monitor_launch.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta
