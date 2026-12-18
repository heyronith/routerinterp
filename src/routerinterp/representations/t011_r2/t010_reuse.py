"""Reuse successfully executed T010 Modal infrastructure for T011-R2.

This module is an intentional thin bridge. It does not invent a parallel Modal
scaffold; production launch/monitor/retrieve go through the same volume CLI,
function-call poll, and artifact-path conventions that T010-B-R1 used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.representations.t011_r2.spec import (
    EXTRACTION_PINS,
    MODELS_VOLUME_NAME,
    VOLUME_REMOTE_PREFIX,
)

VOLUME_MOUNT = "/models"
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
MODELS_VOLUME = DEFAULT_MODELS_VOLUME

# Contract: volume name must match the T010 models volume.
assert MODELS_VOLUME_NAME == MODELS_VOLUME


def poll_function_call(
    function_call_id: str,
    *,
    timeout_seconds: float | None = None,
) -> Any:
    """Reuse T010's FunctionCall.get poller."""
    from modal_jobs.t010_runtime import poll_function_call as t010_poll

    return t010_poll(function_call_id, timeout_seconds=timeout_seconds)


def modal_bin() -> str:
    from routerinterp.representations.execute_t010_smoke import _modal_bin

    return _modal_bin()


def modal_volume_get_directory(
    remote: str,
    dest: Path,
    *,
    modal_cli: str | None = None,
) -> dict[str, Any]:
    """Download a Modal volume directory via the T010 CLI helper."""
    from routerinterp.representations.execute_t010_smoke import (
        _modal_volume_get_directory,
    )

    return _modal_volume_get_directory(modal_cli or modal_bin(), remote, dest)


def modal_volume_ls(
    remote: str,
    *,
    modal_cli: str | None = None,
) -> dict[str, Any]:
    from routerinterp.representations.execute_t010_smoke import _run

    return _run(
        [
            modal_cli or modal_bin(),
            "volume",
            "ls",
            MODELS_VOLUME,
            remote,
        ]
    )


def stop_and_verify_app(app_id: str) -> dict[str, Any]:
    from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id

    return stop_and_verify_by_app_id(app_id)


def session_volume_remote(
    session_id: str, *, launch_id: str | None = None
) -> str:
    """Remote volume path for a session; launch-unique when launch_id set (F7)."""
    if launch_id:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(launch_id))
        return f"{VOLUME_REMOTE_PREFIX}/{safe}/{session_id}"
    return f"{VOLUME_REMOTE_PREFIX}/{session_id}"


def resolve_model_artifact_dir(
    candidate: str | Path | None,
    *,
    volume_mount: str | Path = VOLUME_MOUNT,
    require_exists: bool = True,
) -> Path:
    """Resolve the pinned Huginn artifact directory the way T010 does.

    Prefer an explicit payload path when it exists; otherwise fall back to the
    verified volume layout ``{mount}/{DEFAULT_ARTIFACT_SUBDIR}``.
    """
    mount = Path(volume_mount)
    default = mount / ARTIFACT_SUBDIR
    if candidate is not None and str(candidate).strip():
        path = Path(str(candidate))
        if path.is_dir():
            return path
        if require_exists:
            raise PreflightError(
                f"model artifact_dir does not exist: {path} "
                f"(default would be {default})"
            )
        return path
    if require_exists and not default.is_dir():
        raise PreflightError(
            f"pinned model artifact missing at {default}; "
            f"checkpoint_id={EXTRACTION_PINS['checkpoint_id']}"
        )
    return default


def worker_environment(
    *,
    session_id: str,
    auth_token: str | None = None,
    remote_root: str = "/root",
) -> dict[str, str]:
    """Environment variables that must be active on the remote worker."""
    from routerinterp.representations.t011_r2.session_lifecycle import (
        build_session_launch_plans,
    )
    from routerinterp.representations.t011_r2.spec import (
        AUTH_PROPAGATION_ENV,
        PAID_EXECUTE_ENV,
    )

    plans = build_session_launch_plans()
    if session_id not in plans:
        raise PreflightError(f"unknown session_id for worker env: {session_id!r}")
    env = dict(plans[session_id].env)
    env["ROUTERINTERP_ROOT"] = remote_root
    env["ROUTERINTERP_REQUIRE_REMOTE_LAYOUT"] = "1"
    env[PAID_EXECUTE_ENV] = "1"
    if auth_token:
        env[AUTH_PROPAGATION_ENV] = auth_token
    return env


def apply_worker_environment(env: dict[str, str]) -> dict[str, str]:
    """Apply worker env into ``os.environ``; return the applied mapping."""
    import os

    for key, value in env.items():
        os.environ[key] = value
    return dict(env)
