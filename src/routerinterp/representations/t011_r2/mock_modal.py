"""Mocked Modal lifecycle for T011-R2 positive/negative control tests."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.authorization import (
    build_auth_payload,
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.execute_modal import (
    make_realistic_mock_extract,
    session_orchestrator_body,
)
from routerinterp.representations.t011_r2.pins import expected_runtime_identity
from routerinterp.representations.t011_r2.safeguards import (
    CancelToken,
    ExpenditureWatchdog,
    IncrementalVolumePersistence,
)
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    EXTRACTION_PINS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    RUN_ID_SESSION_A,
    RUN_ID_SESSION_B,
)


class MockModalLifecycle:
    """In-process Modal stand-in. Never contacts the Modal API."""

    contacted_modal = False

    def __init__(
        self,
        *,
        fail_spawn: bool = False,
        interrupt_after: int | None = None,
        app_id: str = "ap-t011r2mock01",
    ) -> None:
        self.fail_spawn = fail_spawn
        self.interrupt_after = interrupt_after
        self.app_id = app_id
        self.app_created = False
        self.stopped: list[str] = []
        self.spawned: list[dict[str, Any]] = []
        self.volume_commits = 0
        self.results: dict[str, Any] = {}

    def create_app(self) -> dict[str, Any]:
        self.app_created = True
        return {
            "app_id": self.app_id,
            "mocked": True,
            "contacted_modal": False,
        }

    def stop(self, app_id: str) -> dict[str, Any]:
        self.stopped.append(app_id)
        return {"ok": True, "app_id": app_id, "stopped": True, "mocked": True}

    def _volume_commit(self) -> None:
        self.volume_commits += 1

    def spawn_session(
        self,
        *,
        session_id: str,
        records: list[dict[str, Any]],
        git_commit_sha: str,
        output_dir: Path,
        paid: bool = True,
        observed_runtime: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.app_created:
            raise RuntimeError("mocked spawn before app creation")
        if self.fail_spawn:
            raise RuntimeError("mocked Modal spawn failed")
        run_id = (
            RUN_ID_SESSION_A
            if session_id == PROPOSED_SESSION_A
            else RUN_ID_SESSION_B
        )
        auth = build_auth_payload(
            git_commit_sha=git_commit_sha,
            run_id=run_id,
            paid_execution_authorized=paid,
        )
        self.spawned.append({"session_id": session_id, "auth": auth})
        cancel = CancelToken()
        extract = make_realistic_mock_extract(seed=7)
        calls = {"n": 0}
        interrupt_after = self.interrupt_after

        def wrapped(record: dict[str, Any], sid: str) -> Any:
            calls["n"] += 1
            if interrupt_after is not None and calls["n"] >= interrupt_after:
                cancel.cancel("mocked_interrupt")
            return extract(record, sid)

        wrapped.is_mock = True  # type: ignore[attr-defined]
        observed = observed_runtime or {
            "checkpoint_hash": EXTRACTION_PINS["checkpoint_hash"],
            "checkpoint_id": EXTRACTION_PINS["checkpoint_id"],
            "hub_revision": EXTRACTION_PINS["hub_revision"],
            "tokenizer_json_sha256": EXTRACTION_PINS["tokenizer_json_sha256"],
            "dtype": EXTRACTION_PINS["dtype"],
            "policy_id": EXTRACTION_PINS["policy_id"],
            "n_recurrences": EXTRACTION_PINS["n_recurrences"],
            "batch_size": EXTRACTION_PINS["batch_size"],
            "special_token_policy": EXTRACTION_PINS["special_token_policy"],
        }
        payload = {
            **auth,
            "session_id": session_id,
            "records": records,
            "runtime_identity": expected_runtime_identity(),
            "observed_runtime": observed,
            "output_dir": str(output_dir),
            "volume_commit_fn": self._volume_commit,
            "volume_commit_every_n": 1,
            "cancel_token": cancel,
            # Mock lifecycle uses unpaid+mock extract; paid auth is tested
            # separately with GPU_EXECUTION_AUTHORIZED monkeypatch.
            "paid_execution_authorized": False if not paid else paid,
        }
        if paid:
            verify_worker_authorization(payload)
        result = session_orchestrator_body(payload, extract_fn=wrapped)
        self.results[session_id] = result
        return result


def run_mocked_paired_lifecycle(
    *,
    records: list[dict[str, Any]],
    output_root: Path,
    git_commit_sha: str = "mock-execution-sha",
    paid: bool = True,
    fail_spawn: bool = False,
    interrupt_after: int | None = None,
    projected_envelope_usd: float = 3.4455992,
    already_spent_usd: float = 0.0,
) -> dict[str, Any]:
    """Positive/negative control over launch → extract → cancel/persist."""
    backend = MockModalLifecycle(
        fail_spawn=fail_spawn, interrupt_after=interrupt_after
    )
    cancel = CancelToken()
    watchdog = ExpenditureWatchdog(
        ceiling_usd=PILOT_PLANNING_CEILING_USD,
        already_spent_usd=already_spent_usd,
        projected_envelope_usd=projected_envelope_usd,
        cancel_token=cancel,
        on_trip=lambda reason: backend.stop(backend.app_id),
    )
    app = backend.create_app()
    watchdog.record(0.0, stage="app_created")
    started = time.monotonic()
    sessions: dict[str, Any] = {}
    try:
        if fail_spawn:
            backend.spawn_session(
                session_id=PROPOSED_SESSION_A,
                records=records,
                git_commit_sha=git_commit_sha,
                output_dir=output_root / PROPOSED_SESSION_A,
                paid=paid,
            )
        for session_id in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
            if cancel.cancelled:
                raise PreflightError(cancel.reason or "cancel_requested")
            sessions[session_id] = backend.spawn_session(
                session_id=session_id,
                records=records,
                git_commit_sha=git_commit_sha,
                output_dir=output_root / session_id,
                paid=paid,
            )
        watchdog.record(projected_envelope_usd, stage="sessions_complete")
        status = "completed"
    except Exception as exc:
        backend.stop(app["app_id"])
        status = "failed"
        return {
            "ok": False,
            "status": status,
            "error": f"{type(exc).__name__}: {exc}",
            "app_id": app["app_id"],
            "stopped": list(backend.stopped),
            "volume_commits": backend.volume_commits,
            "watchdog_events": watchdog.events,
            "contacted_modal": False,
            "elapsed_seconds": time.monotonic() - started,
            "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
        }
    return {
        "ok": True,
        "status": status,
        "app_id": app["app_id"],
        "sessions": {
            sid: {
                "n_records": payload["n_records"],
                "status": payload["status"],
                "authorization": payload.get("authorization"),
                "volume_persistence": payload.get("volume_persistence"),
                "observed_runtime_verified": payload.get(
                    "observed_runtime_verified"
                ),
            }
            for sid, payload in sessions.items()
        },
        "stopped": list(backend.stopped),
        "volume_commits": backend.volume_commits,
        "watchdog_events": watchdog.events,
        "contacted_modal": False,
        "elapsed_seconds": time.monotonic() - started,
        "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
        "persistence": IncrementalVolumePersistence().__class__.__name__,
    }
