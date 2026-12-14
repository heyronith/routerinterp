"""Modal application cancellation with app-id capture and termination verification."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from routerinterp.execution.watchdog import WatchdogCancellationError

# States that count as verified termination evidence.
_TERMINATED_STATES = frozenset({"STOPPED", "DISABLED"})


def capture_app_id(app: Any) -> str:
    """Return the live Modal application id or raise."""
    app_id = getattr(app, "app_id", None)
    if not app_id:
        raise WatchdogCancellationError(
            "cannot cancel: Modal application id not captured"
        )
    return str(app_id)


def read_app_state(app: Any, *, refresh: bool = True) -> dict[str, Any]:
    """Read lifecycle state evidence from ``app.info`` (refresh by default)."""
    info_fn = getattr(app, "info", None)
    if not callable(info_fn):
        raise WatchdogCancellationError(
            "cannot verify cancellation: app.info unavailable"
        )
    info = info_fn(refresh=refresh) if refresh else info_fn()
    lifecycle = getattr(info, "lifecycle", None)
    state_obj = getattr(lifecycle, "state", None) if lifecycle is not None else None
    state_name = getattr(state_obj, "name", None) or str(state_obj)
    return {
        "app_id": str(getattr(info, "app_id", getattr(app, "app_id", "")) or ""),
        "state": str(state_name),
        "stopped_at": getattr(lifecycle, "stopped_at", None) if lifecycle else None,
        "stopped_by": getattr(lifecycle, "stopped_by", None) if lifecycle else None,
        "version": getattr(lifecycle, "version", None) if lifecycle else None,
    }


def stop_and_verify_app(
    app: Any,
    *,
    app_id: str | None = None,
    poll_attempts: int = 20,
    poll_interval_seconds: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Stop a Modal app and verify termination before reporting success.

    Never returns ``ok=True`` without captured ``app_id`` and verified terminal
    state evidence from ``app.info(refresh=True)``.
    """
    captured = app_id or None
    try:
        captured = captured or capture_app_id(app)
    except WatchdogCancellationError as exc:
        return {
            "ok": False,
            "verified": False,
            "app_id": None,
            "method": "app.stop",
            "error": str(exc),
        }

    stopper = getattr(app, "stop", None)
    if not callable(stopper):
        return {
            "ok": False,
            "verified": False,
            "app_id": captured,
            "method": "app.stop",
            "error": "app.stop unavailable",
        }

    try:
        stopper()
    except Exception as exc:  # noqa: BLE001 — must not claim success
        return {
            "ok": False,
            "verified": False,
            "app_id": captured,
            "method": "app.stop",
            "error": f"app.stop raised: {exc}",
        }

    last_state: dict[str, Any] | None = None
    for _ in range(max(1, poll_attempts)):
        try:
            last_state = read_app_state(app, refresh=True)
        except WatchdogCancellationError as exc:
            return {
                "ok": False,
                "verified": False,
                "app_id": captured,
                "method": "app.stop+info",
                "error": str(exc),
            }
        state = str(last_state.get("state", "")).upper()
        if state in _TERMINATED_STATES:
            evidence = {
                "ok": True,
                "verified": True,
                "app_id": captured,
                "method": "app.stop+info",
                "state": state,
                "stopped_at": last_state.get("stopped_at"),
                "stopped_by": last_state.get("stopped_by"),
                "version": last_state.get("version"),
            }
            return evidence
        sleep_fn(poll_interval_seconds)

    return {
        "ok": False,
        "verified": False,
        "app_id": captured,
        "method": "app.stop+info",
        "error": "termination not verified within poll budget",
        "last_state": last_state,
    }
