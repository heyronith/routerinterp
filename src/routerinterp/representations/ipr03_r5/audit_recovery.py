"""Reconnect to the IPR-03-R5.2 routing audit without launching a worker."""

from __future__ import annotations

import json
import time
import traceback
from datetime import UTC, datetime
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


def _write(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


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
    directory = Path(directory)
    identity = persisted_identity(directory)
    app_id = str(identity.get("app_id") or "")
    fc_id = str(identity.get("function_call_id") or "")
    recovery_dir = (
        directory / "recovery" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    )
    recovery_dir.mkdir(parents=True, exist_ok=False)
    record: dict[str, Any] = {
        "identity": identity,
        "spawn_called": False,
        "duplicate_worker_launched": False,
        "started_at": time.time(),
    }
    _write(recovery_dir / "recovery_identity.json", record)
    if not app_id:
        record["status"] = "no_persisted_app_id"
        record["note"] = "No app ID was persisted. Recovery refuses to launch a worker."
        _write(recovery_dir / "recovery.json", record)
        return record

    monitor: dict[str, Any]
    if fc_id:
        try:
            result = backend.poll_call(fc_id, timeout_seconds=poll_timeout_seconds)
            monitor = {"ok": True, "function_call_id": fc_id, "result": result}
        except BaseException as exc:  # noqa: BLE001
            monitor = {
                "ok": False,
                "function_call_id": fc_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
    else:
        monitor = {
            "ok": False,
            "function_call_id": None,
            "error": (
                "function call ID was not persisted; recovery did not start a call"
            ),
        }
    _write(recovery_dir / "monitor.json", monitor)

    try:
        stop = backend.stop_app(app_id)
    except Exception as exc:  # noqa: BLE001
        stop = {
            "ok": False,
            "verified": False,
            "app_id": app_id,
            "error": f"{type(exc).__name__}: {exc}",
        }
    _write(recovery_dir / "stop_and_verify.json", stop)

    try:
        billing = backend.capture_billing(app_id)
    except Exception as exc:  # noqa: BLE001
        billing = {
            "ok": False,
            "app_id": app_id,
            "measured_usd": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    _write(recovery_dir / "billing.json", billing)

    retrieve_dir = recovery_dir / "retrieved"
    try:
        retrieve = backend.volume_get(remote_volume_path, retrieve_dir)
    except Exception as exc:  # noqa: BLE001
        retrieve = {"returncode": 1, "error": f"{type(exc).__name__}: {exc}"}
    _write(recovery_dir / "retrieve.json", retrieve)

    from routerinterp.representations.ipr03_r5.lifecycle import (
        mark_initial_billing_provisional,
        verify_retrieved_stage_artifacts,
    )

    verification: dict[str, Any]
    try:
        verification = verify_retrieved_stage_artifacts(
            retrieve_dir,
            run_id=AUTHORIZED_INVOCATION_ID,
            remote_volume_path=remote_volume_path,
            campaign_id=AUTHORIZED_CAMPAIGN_ID,
        )
    except Exception as exc:  # noqa: BLE001
        verification = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    _write(recovery_dir / "stage_artifact_verification.json", verification)
    if (recovery_dir / "billing.json").is_file():
        mark_initial_billing_provisional(recovery_dir)
    record.update(
        {
            "status": "recovered",
            "monitor_ok": bool(monitor.get("ok")),
            "termination": stop,
            "billing": billing,
            "retrieval": retrieve,
            "artifact_verification": verification,
            "recovery_directory": str(recovery_dir),
            "finished_at": time.time(),
        }
    )
    _write(recovery_dir / "recovery.json", record)
    return record
