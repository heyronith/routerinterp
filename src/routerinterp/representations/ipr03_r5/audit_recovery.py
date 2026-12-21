"""Reconnect to the IPR-03-R5.2 routing audit without launching a worker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.audit_authorization import (
    AUTHORIZED_CAMPAIGN_ID,
    AUTHORIZED_INVOCATION_ID,
)

STAGE = "routing_trace_audit"


def lifecycle_directory(root: Path) -> Path:
    return (
        Path(root)
        / "execution_records/ipr_03_r5_2/lifecycle"
        / STAGE
        / AUTHORIZED_CAMPAIGN_ID
        / AUTHORIZED_INVOCATION_ID
    )


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def persisted_identity(directory: Path) -> dict[str, Any]:
    """Read the app and function-call identities saved by the launcher."""
    directory = Path(directory)
    identity: dict[str, Any] = {}
    sources = []
    for name in (
        "launch_intent.json",
        "app_identity.json",
        "launch_identity.json",
        "launch.json",
    ):
        record = _read(directory / name)
        if not record:
            continue
        sources.append(name)
        for key in ("app_id", "function_call_id", "execution_git_sha"):
            if record.get(key):
                previous = identity.get(key)
                if previous and previous != record[key]:
                    raise PreflightError(
                        f"persisted {key} differs between launch records"
                    )
                identity[key] = record[key]
    for key in ("invocation_id", "campaign_id"):
        values = {
            _read(directory / name).get(key)
            for name in sources
            if _read(directory / name).get(key)
        }
        expected = (
            AUTHORIZED_INVOCATION_ID
            if key == "invocation_id"
            else AUTHORIZED_CAMPAIGN_ID
        )
        if values and values != {expected}:
            raise PreflightError(f"persisted {key} is not the authorized identity")
    identity["sources"] = sources
    identity["invocation_id"] = AUTHORIZED_INVOCATION_ID
    identity["campaign_id"] = AUTHORIZED_CAMPAIGN_ID
    return identity


def recover_audit(
    directory: Path,
    *,
    backend: Any,
    remote_volume_path: str,
    poll_timeout_seconds: float = 2100.0,
) -> dict[str, Any]:
    """Monitor the persisted call, stop its app, and retrieve its artifacts.

    This function never calls ``backend.spawn``.
    """
    from routerinterp.representations.ipr03_r5.stage_recovery import recover_stage

    persisted_identity(directory)
    return recover_stage(
        directory,
        backend=backend,
        remote_volume_path=remote_volume_path,
        invocation_id=AUTHORIZED_INVOCATION_ID,
        campaign_id=AUTHORIZED_CAMPAIGN_ID,
        poll_timeout_seconds=poll_timeout_seconds,
    )
