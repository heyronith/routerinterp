"""Production launch → monitor → retrieve → analyze workflow for T011-R2.

Orchestration and scientific analysis are real. Only Modal/volume external
dependencies may be mocked in tests via :class:`ExternalModalBackend`.
Production analysis never defaults to synthetic activations.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.representations.t011_r2.activations import assert_activation_tensor
from routerinterp.representations.t011_r2.analysis import run_reproducibility_analysis
from routerinterp.representations.t011_r2.execute_production import (
    verify_identical_ids_and_texts,
)
from routerinterp.representations.t011_r2.frozen_directions import (
    load_frozen_full_directions,
)
from routerinterp.representations.t011_r2.historical_loader import (
    load_historical_pilot_activations,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.safeguards import (
    CancelToken,
    ExpenditureWatchdog,
    verify_checkpoint_integrity,
)
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    RUN_ID_SESSION_A,
    RUN_ID_SESSION_B,
    SAMPLE_SEED,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import (
    modal_volume_get_directory,
    poll_function_call,
    session_volume_remote,
    stop_and_verify_app,
)


class ExternalModalBackend(Protocol):
    """External Modal/volume surface. Tests may mock only this protocol."""

    contacted_modal: bool

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any: ...

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]: ...

    def stop_app(self, app_id: str) -> dict[str, Any]: ...


@dataclass
class ProductionModalBackend:
    """Live Modal/volume backend reusing T010 helpers. Contacts Modal."""

    contacted_modal: bool = True

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any:
        return poll_function_call(
            function_call_id, timeout_seconds=timeout_seconds
        )

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]:
        result = modal_volume_get_directory(remote, dest)
        if int(result.get("returncode") or 0) != 0:
            raise PreflightError(
                f"Modal volume get failed for {remote}: "
                f"{result.get('stderr') or result.get('stdout')}"
            )
        return result

    def stop_app(self, app_id: str) -> dict[str, Any]:
        return stop_and_verify_app(app_id)


@dataclass
class MockExternalBackend:
    """Mock ONLY Modal poll / volume / stop. Orchestration stays real."""

    contacted_modal: bool = False
    call_results: dict[str, Any] = field(default_factory=dict)
    volume_trees: dict[str, Path] = field(default_factory=dict)
    stopped: list[str] = field(default_factory=list)
    poll_log: list[str] = field(default_factory=list)
    fail_poll_ids: set[str] = field(default_factory=set)

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> Any:
        del timeout_seconds
        self.poll_log.append(function_call_id)
        if function_call_id in self.fail_poll_ids:
            raise RuntimeError(f"mocked poll failure for {function_call_id}")
        if function_call_id not in self.call_results:
            raise PreflightError(
                f"mocked backend missing result for {function_call_id}"
            )
        return self.call_results[function_call_id]

    def volume_get(self, remote: str, dest: Path) -> dict[str, Any]:
        import shutil

        src = self.volume_trees.get(remote)
        if src is None or not Path(src).is_dir():
            raise PreflightError(f"mocked volume missing remote tree: {remote}")
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        return {
            "returncode": 0,
            "stdout": f"mocked get {remote} -> {dest}",
            "stderr": "",
            "cmd": ["modal", "volume", "get", "--force", remote, str(dest)],
            "contacted_modal": False,
        }

    def stop_app(self, app_id: str) -> dict[str, Any]:
        self.stopped.append(app_id)
        return {
            "ok": True,
            "app_id": app_id,
            "stopped": True,
            "verified": True,
            "mocked": True,
        }


def _run_id_for_session(session_id: str) -> str:
    if session_id == PROPOSED_SESSION_A:
        return RUN_ID_SESSION_A
    if session_id == PROPOSED_SESSION_B:
        return RUN_ID_SESSION_B
    raise PreflightError(f"unknown session_id {session_id!r}")


def monitor_until_termination(
    *,
    app_id: str,
    sessions_spawned: dict[str, dict[str, Any]],
    backend: ExternalModalBackend,
    already_spent_usd: float = 0.0,
    projected_envelope_usd: float | None = None,
    aggregate_limit_seconds: float = AGGREGATE_WATCHDOG_SECONDS,
    ceiling_usd: float = PILOT_PLANNING_CEILING_USD,
) -> dict[str, Any]:
    """Actively poll remote session calls through verified termination.

    Expenditure and aggregate watchdogs remain active for the entire poll loop.
    """
    if not sessions_spawned:
        raise PreflightError("monitor requires sessions_spawned")
    cancel = CancelToken()
    envelope = (
        float(projected_envelope_usd)
        if projected_envelope_usd is not None
        else 0.0
    )

    def _stop() -> dict[str, Any]:
        cancel.cancel("monitor_watchdog_stop")
        return backend.stop_app(app_id)

    expenditure = ExpenditureWatchdog(
        ceiling_usd=ceiling_usd,
        already_spent_usd=already_spent_usd,
        projected_envelope_usd=max(envelope, 0.0),
        cancel_token=cancel,
        on_trip=lambda _reason: _stop(),
    )
    agg = AggregateWatchdog(
        limit_seconds=float(aggregate_limit_seconds),
        stop_fn=_stop,
    )
    agg.start()
    agg.mark_stage("monitor_start")
    expenditure.record(0.0, stage="monitor_start")
    results: dict[str, Any] = {}
    started = time.monotonic()
    try:
        for session_id, meta in sessions_spawned.items():
            if cancel.cancelled:
                raise PreflightError(cancel.reason or "cancel_requested")
            call_id = str(
                meta.get("function_call_id")
                or meta.get("object_id")
                or ""
            )
            if not call_id:
                raise PreflightError(
                    f"session {session_id} missing function_call_id/object_id"
                )
            agg.mark_stage(f"poll_{session_id}")
            remaining = agg.remaining()
            payload = backend.poll_call(call_id, timeout_seconds=remaining)
            results[session_id] = payload
            agg.raise_if_failed()
        agg.mark_stage("sessions_terminated")
        expenditure.record(envelope, stage="sessions_terminated")
        # Verified termination: stop detached app after both sessions complete.
        stop_evidence = backend.stop_app(app_id)
        agg.mark_stage("app_stop_verified")
        status = "completed"
        error = None
    except BaseException as exc:
        stop_evidence = backend.stop_app(app_id)
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        agg.mark_stage("monitor_failed", detail=error)
        return {
            "ok": False,
            "task": TASK_ID,
            "app_id": app_id,
            "status": status,
            "error": error,
            "results": results,
            "stop_evidence": stop_evidence,
            "watchdog_stages": agg.stages,
            "expenditure_events": expenditure.events,
            "contacted_modal": bool(backend.contacted_modal),
            "elapsed_seconds": time.monotonic() - started,
            "cancel_reason": cancel.reason,
        }
    return {
        "ok": True,
        "task": TASK_ID,
        "app_id": app_id,
        "status": status,
        "results": results,
        "stop_evidence": stop_evidence,
        "watchdog_stages": agg.stages,
        "expenditure_events": expenditure.events,
        "contacted_modal": bool(backend.contacted_modal),
        "elapsed_seconds": time.monotonic() - started,
        "sessions": sorted(results),
        "verified_termination": bool(
            stop_evidence.get("ok") or stop_evidence.get("stopped")
        ),
    }


def retrieve_activations_from_volume(
    *,
    dest_root: Path,
    backend: ExternalModalBackend,
    session_ids: tuple[str, ...] = (PROPOSED_SESSION_A, PROPOSED_SESSION_B),
    require_integrity: bool = True,
    expected_execution_sha: str | None = None,
) -> dict[str, Any]:
    """Retrieve genuine session artifacts from the Modal Volume via T010 CLI."""
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    sessions: dict[str, Any] = {}
    for session_id in session_ids:
        remote = session_volume_remote(session_id)
        dest = dest_root / session_id
        get = backend.volume_get(remote, dest)
        # Modal CLI may nest the remote basename under dest; normalize.
        nested = dest / Path(remote).name
        if nested.is_dir() and not (dest / "checkpoint.json").is_file():
            import shutil

            for child in nested.iterdir():
                target = dest / child.name
                if target.exists():
                    if target.is_dir():
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                shutil.move(str(child), str(target))
            shutil.rmtree(nested, ignore_errors=True)
        integrity = None
        if require_integrity:
            integrity = verify_checkpoint_integrity(
                dest,
                expected_run_id=_run_id_for_session(session_id),
                expected_execution_sha=expected_execution_sha,
                require_complete=True,
            )
        npy = list(dest.glob("*.npy")) if dest.is_dir() else []
        sessions[session_id] = {
            "remote": remote,
            "dest": str(dest),
            "n_activation_files": len(npy),
            "checkpoint_present": (dest / "checkpoint.json").is_file(),
            "integrity": integrity,
            "volume_get": {
                "returncode": get.get("returncode"),
                "contacted_modal": bool(backend.contacted_modal),
            },
        }
    return {
        "ok": True,
        "dest_root": str(dest_root),
        "sessions": sessions,
        "genuine_artifacts": True,
        "synthetic": False,
        "contacted_modal": bool(backend.contacted_modal),
    }


def load_retrieved_session_activations(
    output_root: Path,
    *,
    require_integrity: bool = True,
    expected_execution_sha: str | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Load A/B activations from retrieved (or local mirror) session dirs."""
    output_root = Path(output_root)
    out: dict[str, dict[str, np.ndarray]] = {}
    for session_id, key in (
        (PROPOSED_SESSION_A, "session_a"),
        (PROPOSED_SESSION_B, "session_b"),
    ):
        directory = output_root / session_id
        if require_integrity:
            verify_checkpoint_integrity(
                directory,
                expected_run_id=_run_id_for_session(session_id),
                expected_execution_sha=expected_execution_sha,
                require_complete=True,
            )
        ckpt = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
        completed = list(ckpt.get("completed_ids") or [])
        if len(completed) != PILOT_N_RECORDS:
            raise PreflightError(
                f"{session_id} has {len(completed)} activations; "
                f"need {PILOT_N_RECORDS}"
            )
        acts: dict[str, np.ndarray] = {}
        for rid in completed:
            path = directory / f"{rid}.npy"
            acts[rid] = assert_activation_tensor(np.load(path), record_id=rid)
        out[key] = acts
    return out


def analyze_retrieved_activations(
    root: Path,
    *,
    activations_root: Path,
    n_bootstrap: int = 32,
    expected_execution_sha: str | None = None,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Scientific analysis over genuine retrieved activations.

    ``allow_synthetic`` is hard-refused in production paths; tests that need a
    synthetic stand-in must call analysis helpers directly, not this entrypoint
    with a silent default.
    """
    if allow_synthetic:
        raise PreflightError(
            "production analyze_retrieved_activations refuses allow_synthetic; "
            "do not default scientific analysis to synthetic data"
        )
    rows = load_pilot_extraction_rows(root)
    historical = load_historical_pilot_activations(root)
    retrieved = load_retrieved_session_activations(
        activations_root,
        require_integrity=True,
        expected_execution_sha=expected_execution_sha,
    )
    activations = {
        "historical": historical["activations"],
        "session_a": retrieved["session_a"],
        "session_b": retrieved["session_b"],
    }
    identity_gate = verify_identical_ids_and_texts(rows, activations)
    frozen = None
    try:
        frozen = load_frozen_full_directions(root)
    except (FileNotFoundError, KeyError, ValueError):
        frozen = None
    analysis = run_reproducibility_analysis(
        record_ids=[str(r["record_id"]) for r in rows],
        topics=[
            str(r.get("pilot_topic") or r.get("topic_or_scenario_family"))
            for r in rows
        ],
        categories=[str(r["research_category"]) for r in rows],
        original_sessions=[
            str(r.get("pilot_original_session") or "unknown") for r in rows
        ],
        activations=activations,
        seed=SAMPLE_SEED,
        frozen_full_discovery=frozen,
        n_bootstrap=n_bootstrap,
    )
    return {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "identity_gate": identity_gate,
        "unified_decision": analysis["unified_decision"],
        "component_decisions": analysis["component_decisions"],
        "analysis": analysis,
        "activations_root": str(activations_root),
    }


def record_execution_status(
    *,
    launch: dict[str, Any] | None = None,
    monitor: dict[str, Any] | None = None,
    retrieve: dict[str, Any] | None = None,
    analyze: dict[str, Any] | None = None,
    expenditure_usd: float = 0.0,
    git_commit_sha: str,
    working_tree: str,
) -> dict[str, Any]:
    """Record actual execution status, spend, provenance, and science results."""
    return {
        "task": TASK_ID,
        "git_commit_sha": git_commit_sha,
        "working_tree": working_tree,
        "gpu_jobs_executed": bool(
            launch
            and launch.get("ok")
            and not launch.get("refused")
            and (launch.get("launch") or launch).get("app_id")
        ),
        "launch_refused": bool(launch and launch.get("refused")),
        "monitor_ok": bool(monitor and monitor.get("ok")),
        "monitor_status": (monitor or {}).get("status"),
        "retrieve_ok": bool(retrieve and retrieve.get("ok")),
        "retrieve_genuine": bool(retrieve and retrieve.get("genuine_artifacts")),
        "analyze_ok": bool(analyze and analyze.get("ok")),
        "analyze_synthetic": bool(analyze and analyze.get("synthetic")),
        "unified_decision": (analyze or {}).get("unified_decision"),
        "component_decisions": (analyze or {}).get("component_decisions"),
        "expenditure_usd": float(expenditure_usd),
        "ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "recorded_at_unix": time.time(),
        "stop_for_independent_audit": True,
    }
