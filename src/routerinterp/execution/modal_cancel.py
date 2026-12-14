"""Modal 1.7.0 application cancellation with verified termination evidence.

Pinned SDK interfaces used (Modal ``1.7.0``):

- ``modal.App.stop(*, client=None) -> None``
- ``modal.App.info(refresh: bool = False) -> AppInfo``
  (``AppInfo.app_id``, ``AppInfo.lifecycle.state`` / ``stopped_at`` / ``stopped_by``)
- ``modal.App.lookup(name_or_app_id, *, client=None, environment_name=None,
  create_if_missing=False) -> App`` — App ID form ``ap-...`` looks up that exact
  App (works for ephemeral ``app.run()`` Apps and stopped Apps).

CLI fallback (independent of the in-process handle):

- ``modal app stop -y <app_id>``
- ``modal app info --json <app_id>`` — termination evidence for that exact ID
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from typing import Any

from routerinterp.execution.watchdog import WatchdogCancellationError

# States that count as verified termination evidence (Modal AppState names).
_TERMINATED_STATES = frozenset({"STOPPED", "DISABLED"})

# Modal App IDs are ``ap-`` followed by alphanumeric characters.
_APP_ID_RE = re.compile(r"^ap-[A-Za-z0-9]+$")

MODAL_SDK_CANCEL_INTERFACES = {
    "sdk_version_required": "1.7.0",
    "App.stop": "App.stop(*, client: Client | None = None) -> None",
    "App.info": "App.info(refresh: bool = False) -> AppInfo",
    "App.lookup": (
        "App.lookup(name: str, *, client=None, environment_name=None, "
        "create_if_missing=False) -> App"
    ),
    "cli_stop": "modal app stop -y <app_id>",
    "cli_info": "modal app info --json <app_id>",
}


def is_modal_app_id(value: str | None) -> bool:
    return bool(value and _APP_ID_RE.match(str(value)))


def verify_modal_sdk_cancel_interfaces(
    modal_module: Any | None = None,
) -> dict[str, Any]:
    """Inspect the installed Modal SDK for the cancel/verify surface used here."""
    import inspect

    if modal_module is None:
        import modal as modal_module  # type: ignore[no-redef]

    version = getattr(modal_module, "__version__", None)
    app_cls = getattr(modal_module, "App", None)
    if app_cls is None:
        raise RuntimeError("modal.App missing from installed SDK")
    stop_sig = str(inspect.signature(app_cls.stop))
    info_sig = str(inspect.signature(app_cls.info))
    lookup_sig = str(inspect.signature(app_cls.lookup))
    evidence = {
        "ok": version == "1.7.0",
        "sdk_version": version,
        "App.stop": stop_sig,
        "App.info": info_sig,
        "App.lookup": lookup_sig,
        "cli_stop": MODAL_SDK_CANCEL_INTERFACES["cli_stop"],
        "cli_info": MODAL_SDK_CANCEL_INTERFACES["cli_info"],
        "interfaces": dict(MODAL_SDK_CANCEL_INTERFACES),
    }
    if version != "1.7.0":
        raise RuntimeError(
            f"Modal SDK {version!r} != pinned 1.7.0 for cancellation interfaces"
        )
    if "client" not in stop_sig:
        raise RuntimeError(f"unexpected App.stop signature: {stop_sig}")
    if "refresh" not in info_sig:
        raise RuntimeError(f"unexpected App.info signature: {info_sig}")
    if "create_if_missing" not in lookup_sig:
        raise RuntimeError(f"unexpected App.lookup signature: {lookup_sig}")
    return evidence


def capture_app_id(app: Any) -> str:
    """Return the live Modal application id or raise."""
    app_id = getattr(app, "app_id", None)
    if not is_modal_app_id(str(app_id) if app_id else None):
        raise WatchdogCancellationError(
            "cannot cancel: Modal application id not captured "
            f"(got {app_id!r})"
        )
    return str(app_id)


def cli_stop_command(app_id: str) -> list[str]:
    if not is_modal_app_id(app_id):
        raise ValueError(f"invalid Modal app id for CLI stop: {app_id!r}")
    return ["modal", "app", "stop", "-y", app_id]


def cli_info_command(app_id: str) -> list[str]:
    if not is_modal_app_id(app_id):
        raise ValueError(f"invalid Modal app id for CLI info: {app_id!r}")
    return ["modal", "app", "info", "--json", app_id]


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
    reported_id = str(getattr(info, "app_id", getattr(app, "app_id", "")) or "")
    return {
        "app_id": reported_id,
        "state": str(state_name),
        "stopped_at": getattr(lifecycle, "stopped_at", None) if lifecycle else None,
        "stopped_by": getattr(lifecycle, "stopped_by", None) if lifecycle else None,
        "version": getattr(lifecycle, "version", None) if lifecycle else None,
    }


def _evidence_matches_app_id(evidence: Mapping[str, Any], app_id: str) -> bool:
    reported = str(evidence.get("app_id") or "")
    return bool(reported) and reported == app_id


def pre_app_id_timeout_result(*, detail: str | None = None) -> dict[str, Any]:
    """Fail-closed result when timeout fires before ``app_id`` is captured."""
    return {
        "ok": False,
        "verified": False,
        "app_id": None,
        "method": "pre_app_id_timeout",
        "pre_app_id_timeout": True,
        "error": (
            "aggregate timeout before Modal application id capture; "
            "cannot claim remote termination without an exact app_id. "
            "Obtain the ephemeral app id via `modal app list --json` "
            "(match name routerinterp-huginn-gpu) then run the CLI fallback."
        ),
        "detail": detail,
        "cli_fallback_template": (
            "modal app stop -y <app_id> && modal app info --json <app_id>"
        ),
        "sdk_fallback": (
            "modal.App.lookup('<app_id>'); app.stop(); "
            "app.info(refresh=True) and assert info.app_id == '<app_id>'"
        ),
    }


def stop_and_verify_app(
    app: Any,
    *,
    app_id: str | None = None,
    poll_attempts: int = 20,
    poll_interval_seconds: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Stop a Modal app and verify termination for that exact ``app_id``.

    Never returns ``ok=True`` without captured ``app_id``, verified terminal
    state from ``app.info(refresh=True)``, and evidence ``app_id`` equality.
    """
    captured = app_id if is_modal_app_id(app_id) else None
    if captured is None:
        try:
            captured = capture_app_id(app)
        except WatchdogCancellationError:
            return pre_app_id_timeout_result(
                detail="stop_and_verify_app without captured app_id"
            )

    stopper = getattr(app, "stop", None)
    if not callable(stopper):
        return {
            "ok": False,
            "verified": False,
            "app_id": captured,
            "method": "app.stop",
            "error": "app.stop unavailable",
            "cli_fallback": " ".join(cli_stop_command(captured)),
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
            "cli_fallback": " ".join(cli_stop_command(captured)),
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
                "cli_fallback": " ".join(cli_stop_command(captured)),
            }
        if not _evidence_matches_app_id(last_state, captured):
            return {
                "ok": False,
                "verified": False,
                "app_id": captured,
                "method": "app.stop+info",
                "error": (
                    "termination evidence app_id mismatch: "
                    f"expected {captured!r} got {last_state.get('app_id')!r}"
                ),
                "last_state": last_state,
            }
        state = str(last_state.get("state", "")).upper()
        if state in _TERMINATED_STATES:
            return {
                "ok": True,
                "verified": True,
                "app_id": captured,
                "evidence_app_id": last_state.get("app_id"),
                "method": "app.stop+info",
                "state": state,
                "stopped_at": last_state.get("stopped_at"),
                "stopped_by": last_state.get("stopped_by"),
                "version": last_state.get("version"),
                "app_id_matched": True,
            }
        sleep_fn(poll_interval_seconds)

    return {
        "ok": False,
        "verified": False,
        "app_id": captured,
        "method": "app.stop+info",
        "error": "termination not verified within poll budget",
        "last_state": last_state,
        "cli_fallback": " ".join(cli_stop_command(captured)),
    }


def stop_and_verify_by_app_id(
    app_id: str,
    *,
    modal_module: Any | None = None,
    poll_attempts: int = 20,
    poll_interval_seconds: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Cancel via ``App.lookup(app_id)`` and verify evidence for that exact ID."""
    if not is_modal_app_id(app_id):
        return {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "method": "App.lookup+stop+info",
            "error": f"invalid app_id: {app_id!r}",
        }
    if modal_module is None:
        import modal as modal_module  # type: ignore[no-redef]

    try:
        app = modal_module.App.lookup(app_id, create_if_missing=False)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "method": "App.lookup+stop+info",
            "error": f"App.lookup failed: {exc}",
            "cli_fallback": " ".join(cli_stop_command(app_id)),
        }
    return stop_and_verify_app(
        app,
        app_id=app_id,
        poll_attempts=poll_attempts,
        poll_interval_seconds=poll_interval_seconds,
        sleep_fn=sleep_fn,
    )


def cli_stop_and_verify(
    app_id: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    modal_bin: str | None = None,
) -> dict[str, Any]:
    """Independent CLI cancellation fallback for an exact Modal application ID.

    Runs ``modal app stop -y <app_id>`` then ``modal app info --json <app_id>``
    and accepts success only when the info payload's app id matches and the
    lifecycle state is terminated.
    """
    if not is_modal_app_id(app_id):
        return {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "method": "cli:modal app stop+info",
            "error": f"invalid app_id: {app_id!r}",
        }
    binary = modal_bin or shutil.which("modal") or "modal"
    run = runner or (
        lambda cmd: subprocess.run(
            cmd, check=False, capture_output=True, text=True
        )
    )
    stop_cmd = [binary, "app", "stop", "-y", app_id]
    stop_proc = run(stop_cmd)
    if stop_proc.returncode != 0:
        return {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "method": "cli:modal app stop+info",
            "error": (
                f"modal app stop failed rc={stop_proc.returncode}: "
                f"{(stop_proc.stderr or stop_proc.stdout or '').strip()}"
            ),
            "stop_command": stop_cmd,
        }

    info_cmd = [binary, "app", "info", "--json", app_id]
    info_proc = run(info_cmd)
    if info_proc.returncode != 0:
        return {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "method": "cli:modal app stop+info",
            "error": (
                f"modal app info failed rc={info_proc.returncode}: "
                f"{(info_proc.stderr or info_proc.stdout or '').strip()}"
            ),
            "stop_command": stop_cmd,
            "info_command": info_cmd,
        }
    try:
        payload = json.loads(info_proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "method": "cli:modal app stop+info",
            "error": f"modal app info JSON parse failed: {exc}",
            "raw_stdout": info_proc.stdout,
        }

    reported_id = _extract_app_id(payload)
    state = _extract_state(payload)
    if reported_id != app_id:
        return {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "method": "cli:modal app stop+info",
            "error": (
                "CLI termination evidence app_id mismatch: "
                f"expected {app_id!r} got {reported_id!r}"
            ),
            "state": state,
            "payload": payload,
        }
    if str(state).upper() not in _TERMINATED_STATES:
        return {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "evidence_app_id": reported_id,
            "method": "cli:modal app stop+info",
            "error": f"CLI evidence state not terminated: {state!r}",
            "state": state,
            "payload": payload,
        }
    return {
        "ok": True,
        "verified": True,
        "app_id": app_id,
        "evidence_app_id": reported_id,
        "method": "cli:modal app stop+info",
        "state": str(state).upper(),
        "app_id_matched": True,
        "stop_command": stop_cmd,
        "info_command": info_cmd,
        "payload": payload,
    }


def _extract_app_id(payload: Mapping[str, Any]) -> str:
    for key in ("app_id", "App ID", "id"):
        if payload.get(key):
            return str(payload[key])
    nested = payload.get("app") or payload.get("App") or {}
    if isinstance(nested, Mapping) and nested.get("app_id"):
        return str(nested["app_id"])
    return ""


def _extract_state(payload: Mapping[str, Any]) -> str:
    for key in ("state", "State", "app_state"):
        if payload.get(key) is not None:
            value = payload[key]
            return getattr(value, "name", None) or str(value)
    lifecycle = payload.get("lifecycle") or payload.get("Lifecycle") or {}
    if isinstance(lifecycle, Mapping):
        value = lifecycle.get("state") or lifecycle.get("State")
        if value is not None:
            return getattr(value, "name", None) or str(value)
    return ""


def cancel_with_sdk_or_cli(
    app_id: str,
    *,
    prefer_cli: bool = False,
    modal_module: Any | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Try SDK lookup-stop-verify, optionally falling back to the CLI path."""
    if prefer_cli:
        return cli_stop_and_verify(app_id, runner=runner)
    sdk = stop_and_verify_by_app_id(app_id, modal_module=modal_module)
    if sdk.get("ok") and sdk.get("verified"):
        return sdk
    cli = cli_stop_and_verify(app_id, runner=runner)
    cli["sdk_attempt"] = sdk
    return cli
