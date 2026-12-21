"""Reconnect to a detached IPR-03-R5 stage without launching a worker."""

from __future__ import annotations

import json
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def persisted_identity(
    directory: Path,
    *,
    invocation_id: str | None = None,
    campaign_id: str | None = None,
) -> dict[str, Any]:
    directory = Path(directory)
    identity: dict[str, Any] = {}
    sources: list[str] = []
    observed: dict[str, set[str]] = {"invocation_id": set(), "campaign_id": set()}
    for name in (
        "launch_intent.json",
        "app_identity.json",
        "launch_identity.json",
        "launch.json",
        "lifecycle_summary.json",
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
        for key in observed:
            if record.get(key):
                observed[key].add(str(record[key]))
    for key, expected in (
        ("invocation_id", invocation_id),
        ("campaign_id", campaign_id),
    ):
        values = observed[key]
        if len(values) > 1:
            raise PreflightError(f"persisted {key} differs between launch records")
        if expected is not None and values and values != {expected}:
            raise PreflightError(f"persisted {key} differs from {expected}")
        if values:
            identity[key] = next(iter(values))
        elif expected is not None:
            identity[key] = expected
    identity["sources"] = sources
    return identity


def interrupted_recoveries(directory: Path) -> list[str]:
    root = Path(directory) / "recovery"
    if not root.is_dir():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and not (path / "recovery.json").is_file()
    )


def recover_stage(
    directory: Path,
    *,
    backend: Any,
    remote_volume_path: str,
    invocation_id: str,
    campaign_id: str,
    poll_timeout_seconds: float = 2100.0,
) -> dict[str, Any]:
    """Monitor the persisted call, then stop, bill and retrieve.

    This function never calls ``backend.spawn``. Termination, billing and
    retrieval run in ``finally`` so an interrupted monitor still leaves that
    evidence when the process can continue handling the interruption.
    """
    directory = Path(directory)
    identity = persisted_identity(
        directory, invocation_id=invocation_id, campaign_id=campaign_id
    )
    app_id = str(identity.get("app_id") or "")
    fc_id = str(identity.get("function_call_id") or "")
    earlier_interruptions = interrupted_recoveries(directory)
    recovery_dir = (
        directory / "recovery" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    )
    recovery_dir.mkdir(parents=True, exist_ok=False)
    record: dict[str, Any] = {
        "identity": identity,
        "spawn_called": False,
        "duplicate_worker_launched": False,
        "earlier_interrupted_recoveries": earlier_interruptions,
        "started_at": time.time(),
        "status": "started",
    }
    _write(recovery_dir / "recovery_identity.json", record)
    if not app_id:
        record["status"] = "no_persisted_app_id"
        record["note"] = "No app ID was persisted. Recovery refuses to launch a worker."
        _write(recovery_dir / "recovery.json", record)
        return record

    monitor: dict[str, Any] = {"ok": False}
    stop: dict[str, Any] = {}
    billing: dict[str, Any] = {}
    retrieve: dict[str, Any] = {}
    verification: dict[str, Any] = {}
    interrupted: BaseException | None = None
    try:
        if fc_id:
            try:
                result = backend.poll_call(fc_id, timeout_seconds=poll_timeout_seconds)
                monitor = {
                    "ok": True,
                    "function_call_id": fc_id,
                    "result": result,
                }
            except Exception as exc:  # noqa: BLE001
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
    except BaseException as exc:  # noqa: BLE001
        interrupted = exc
        monitor = {
            "ok": False,
            "function_call_id": fc_id or None,
            "interrupted": True,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        _write(recovery_dir / "monitor.json", monitor)
        try:
            stop = backend.stop_app(app_id)
        except BaseException as exc:  # noqa: BLE001
            stop = {
                "ok": False,
                "verified": False,
                "app_id": app_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
        _write(recovery_dir / "stop_and_verify.json", stop)
        try:
            billing = backend.capture_billing(app_id)
        except BaseException as exc:  # noqa: BLE001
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
        except BaseException as exc:  # noqa: BLE001
            retrieve = {
                "returncode": 1,
                "error": f"{type(exc).__name__}: {exc}",
            }
        _write(recovery_dir / "retrieve.json", retrieve)
        from routerinterp.representations.ipr03_r5.lifecycle import (
            mark_initial_billing_provisional,
            verify_retrieved_stage_artifacts,
        )

        try:
            verification = verify_retrieved_stage_artifacts(
                retrieve_dir,
                run_id=invocation_id,
                remote_volume_path=remote_volume_path,
                campaign_id=campaign_id,
            )
        except BaseException as exc:  # noqa: BLE001
            verification = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        _write(recovery_dir / "stage_artifact_verification.json", verification)
        try:
            mark_initial_billing_provisional(recovery_dir)
        except BaseException as exc:  # noqa: BLE001
            verification = {
                **verification,
                "billing_provisional_error": f"{type(exc).__name__}: {exc}",
            }
        record.update(
            {
                "status": "interrupted" if interrupted is not None else "recovered",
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
    if interrupted is not None:
        raise interrupted
    return record
