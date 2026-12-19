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
    assert_independent_session_bindings,
    verify_checkpoint_integrity,
)
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    EXTRACTOR_KIND_PATH_C_REMOTE,
    N_BOOTSTRAP,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PRODUCTION_EXTRACTOR_KIND,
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
        return poll_function_call(function_call_id, timeout_seconds=timeout_seconds)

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
        custom = getattr(self, "_stop", None)
        if isinstance(custom, dict):
            body = dict(custom)
            body.setdefault("app_id", app_id)
            return body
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


def normalize_launch_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested launch stdout into the monitor state contract (F6)."""
    if not isinstance(payload, dict):
        raise PreflightError("launch state must be a dict")
    nested = payload.get("launch") if isinstance(payload.get("launch"), dict) else None
    src = nested if nested and nested.get("app_id") else payload
    app_id = src.get("app_id") or payload.get("app_id")
    sessions = src.get("sessions_spawned") or payload.get("sessions_spawned")
    launched_at = (
        src.get("launched_at_unix") or payload.get("launched_at_unix") or time.time()
    )
    envelope = None
    preflight = src.get("preflight") or payload.get("preflight") or {}
    if isinstance(preflight, dict):
        envelope = (preflight.get("expenditure_estimate", {}) or {}).get(
            "paired_sessions_envelope_usd"
        )
        if envelope is None:
            envelope = (preflight.get("cumulative") or {}).get("projected_usd")
    return {
        "app_id": app_id,
        "sessions_spawned": sessions,
        "launched_at_unix": float(launched_at),
        "projected_envelope_usd": envelope,
        "git_commit_sha": src.get("git_commit_sha") or payload.get("git_commit_sha"),
        "launch_id": src.get("launch_id") or payload.get("launch_id"),
        "aggregate_watchdog_seconds": src.get("aggregate_watchdog_seconds")
        or payload.get("aggregate_watchdog_seconds")
        or AGGREGATE_WATCHDOG_SECONDS,
    }


def persist_launch_state(path: Path, launch_result: dict[str, Any]) -> dict[str, Any]:
    """Atomically persist launch state consumable by ``monitor --state-path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nested = launch_result.get("launch") if "launch" in launch_result else launch_result
    if not isinstance(nested, dict):
        nested = launch_result
    state = {
        "app_id": nested.get("app_id"),
        "sessions_spawned": nested.get("sessions_spawned"),
        "launched_at_unix": float(nested.get("launched_at_unix") or time.time()),
        "git_commit_sha": nested.get("git_commit_sha"),
        "launch_id": nested.get("launch_id"),
        "preflight": nested.get("preflight"),
        "aggregate_watchdog_seconds": nested.get("aggregate_watchdog_seconds")
        or AGGREGATE_WATCHDOG_SECONDS,
        "projected_envelope_usd": (
            (nested.get("preflight") or {})
            .get("expenditure_estimate", {})
            .get("paired_sessions_envelope_usd")
        ),
        "task": TASK_ID,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return state


def validate_session_payload(
    payload: dict[str, Any], *, session_id: str
) -> dict[str, Any]:
    """Require completed session payloads (IER-01-F3)."""
    if not isinstance(payload, dict):
        raise PreflightError(f"{session_id}: payload is not a dict")
    status = payload.get("status")
    if status != "completed":
        raise PreflightError(f"{session_id}: status {status!r} != completed")
    n_records = int(payload.get("n_records") or 0)
    if n_records != PILOT_N_RECORDS:
        raise PreflightError(
            f"{session_id}: n_records {n_records} != {PILOT_N_RECORDS}"
        )
    integrity = payload.get("checkpoint_integrity") or {}
    if integrity.get("ok") is not True:
        raise PreflightError(f"{session_id}: checkpoint_integrity.ok is not True")
    observed = payload.get("observed_runtime") or {}
    if observed.get("ok") is not True:
        raise PreflightError(f"{session_id}: observed_runtime.ok is not True")
    return {"ok": True, "session_id": session_id, "n_records": n_records}


def _verified_termination(stop_evidence: dict[str, Any], *, app_id: str) -> bool:
    if not isinstance(stop_evidence, dict):
        return False
    if stop_evidence.get("verified") is not True:
        return False
    observed_id = stop_evidence.get("app_id")
    if observed_id is not None and str(observed_id) != str(app_id):
        return False
    return True


def monitor_until_termination(
    *,
    app_id: str,
    sessions_spawned: dict[str, dict[str, Any]],
    backend: ExternalModalBackend,
    already_spent_usd: float = 0.0,
    projected_envelope_usd: float | None = None,
    aggregate_limit_seconds: float = AGGREGATE_WATCHDOG_SECONDS,
    ceiling_usd: float = PILOT_PLANNING_CEILING_USD,
    launched_at_unix: float | None = None,
) -> dict[str, Any]:
    """Actively poll remote session calls through verified termination.

    Expenditure and aggregate watchdogs remain active for the entire poll loop.
    Aggregate deadline is measured from ``launched_at_unix`` when provided (F6).
    """
    if not sessions_spawned:
        raise PreflightError("monitor requires sessions_spawned")
    cancel = CancelToken()
    envelope = (
        float(projected_envelope_usd) if projected_envelope_usd is not None else 0.0
    )
    if launched_at_unix is not None:
        elapsed_since_launch = max(0.0, time.time() - float(launched_at_unix))
        remaining_budget = max(
            1.0, float(aggregate_limit_seconds) - elapsed_since_launch
        )
    else:
        remaining_budget = float(aggregate_limit_seconds)

    def _stop() -> dict[str, Any]:
        cancel.cancel("monitor_watchdog_stop")
        evidence = backend.stop_app(app_id)
        if not _verified_termination(evidence, app_id=app_id):
            # CLI fallback when SDK verification fails (IER-01-F3).
            try:
                from routerinterp.execution.modal_cancel import (
                    cli_stop_and_verify,
                )

                evidence = cli_stop_and_verify(app_id)
            except Exception as exc:  # noqa: BLE001
                evidence = {
                    **(evidence if isinstance(evidence, dict) else {}),
                    "ok": False,
                    "verified": False,
                    "cli_fallback_error": f"{type(exc).__name__}: {exc}",
                }
        return evidence

    expenditure = ExpenditureWatchdog(
        ceiling_usd=ceiling_usd,
        already_spent_usd=already_spent_usd,
        projected_envelope_usd=max(envelope, 0.0),
        cancel_token=cancel,
        on_trip=lambda _reason: _stop(),
    )
    agg = AggregateWatchdog(
        limit_seconds=remaining_budget,
        stop_fn=_stop,
    )
    if launched_at_unix is not None:
        # Backdate the watchdog clock so launch→monitor gap is covered.
        agg.started_at = time.monotonic() - max(
            0.0, time.time() - float(launched_at_unix)
        )
    else:
        agg.start()
    poller = agg.start_background_poller(interval_seconds=1.0)
    results: dict[str, Any] = {}
    started = time.monotonic()
    stop_evidence: dict[str, Any] = {}
    status = "failed"
    ok = False
    error: str | None = None
    try:
        agg.mark_stage("monitor_start")
        expenditure.record(0.0, stage="monitor_start")
        for session_id, meta in sessions_spawned.items():
            if cancel.cancelled:
                raise PreflightError(cancel.reason or "cancel_requested")
            call_id = str(meta.get("function_call_id") or meta.get("object_id") or "")
            if not call_id:
                raise PreflightError(
                    f"session {session_id} missing function_call_id/object_id"
                )
            agg.mark_stage(f"poll_{session_id}")
            remaining = agg.remaining()
            payload = backend.poll_call(call_id, timeout_seconds=remaining)
            validate_session_payload(payload, session_id=session_id)
            results[session_id] = payload
            agg.raise_if_failed()
        agg.mark_stage("sessions_terminated")
        expenditure.record(envelope, stage="sessions_terminated")
        stop_evidence = backend.stop_app(app_id)
        if not _verified_termination(stop_evidence, app_id=app_id):
            stop_evidence = _stop()
        verified = _verified_termination(stop_evidence, app_id=app_id)
        if not verified:
            raise PreflightError(
                f"termination not verified for app_id={app_id!r}: {stop_evidence}"
            )
        agg.mark_stage("app_stop_verified")
        status = "completed"
        ok = True
        error = None
    except BaseException as exc:
        try:
            stop_evidence = backend.stop_app(app_id)
        except Exception as stop_exc:  # noqa: BLE001
            stop_evidence = {
                "ok": False,
                "verified": False,
                "error": f"{type(stop_exc).__name__}: {stop_exc}",
            }
        if not _verified_termination(stop_evidence, app_id=app_id):
            try:
                stop_evidence = _stop()
            except Exception:  # noqa: BLE001
                pass
        status = "failed"
        ok = False
        error = f"{type(exc).__name__}: {exc}"
        try:
            agg.mark_stage("monitor_failed", detail=error)
        except Exception:  # noqa: BLE001 — already failing
            pass
    finally:
        agg.stop_background_poller(poller)
    verified = _verified_termination(stop_evidence, app_id=app_id)
    return {
        "ok": bool(ok and verified and status == "completed"),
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
        "sessions": sorted(results),
        "verified_termination": verified,
        "launched_at_unix": launched_at_unix,
        "aggregate_limit_seconds_effective": remaining_budget,
        "cancel_reason": cancel.reason,
    }


def _assert_production_extractor_bindings(
    sessions: dict[str, dict[str, Any]],
    *,
    allow_mock_artifacts: bool,
) -> dict[str, Any]:
    """Derive genuine/synthetic from extractor_kind; refuse mocks in production."""
    kinds = []
    bindings = {}
    for session_id, meta in sessions.items():
        binding = (meta.get("integrity") or {}).get("binding")
        if binding is None:
            ckpt_path = Path(meta["dest"]) / "checkpoint.json"
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            binding = ckpt.get("binding") or {}
        kinds.append(binding.get("extractor_kind"))
        bindings[session_id] = binding
    if not allow_mock_artifacts:
        for session_id, binding in bindings.items():
            kind = binding.get("extractor_kind")
            if kind != PRODUCTION_EXTRACTOR_KIND:
                raise PreflightError(
                    f"{session_id}: extractor_kind {kind!r} != "
                    f"{PRODUCTION_EXTRACTOR_KIND!r}; production refuses "
                    "synthetic/mock artifacts (IER-01-F5)"
                )
        assert_independent_session_bindings(
            bindings[PROPOSED_SESSION_A], bindings[PROPOSED_SESSION_B]
        )
    synthetic = any(k != EXTRACTOR_KIND_PATH_C_REMOTE for k in kinds)
    return {
        "extractor_kinds": kinds,
        "synthetic": synthetic,
        "genuine_artifacts": (not synthetic) and not allow_mock_artifacts,
        "bindings": {
            sid: {
                "extractor_kind": b.get("extractor_kind"),
                "container_id": b.get("container_id"),
                "model_init_id": b.get("model_init_id"),
            }
            for sid, b in bindings.items()
        },
    }


def retrieve_activations_from_volume(
    *,
    dest_root: Path,
    backend: ExternalModalBackend,
    session_ids: tuple[str, ...] = (PROPOSED_SESSION_A, PROPOSED_SESSION_B),
    require_integrity: bool = True,
    expected_execution_sha: str | None = None,
    allow_mock_artifacts: bool = False,
    remote_prefix_override: str | None = None,
    launch_id: str | None = None,
    sessions_spawned: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Retrieve genuine session artifacts from the Modal Volume via T010 CLI."""
    if not expected_execution_sha:
        raise PreflightError("retrieve requires expected_execution_sha (IER-01-F5)")
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    sessions: dict[str, Any] = {}
    for session_id in session_ids:
        spawned = (sessions_spawned or {}).get(session_id) or {}
        if spawned.get("volume_remote"):
            remote = str(spawned["volume_remote"])
        elif spawned.get("output_dir"):
            # Strip volume mount prefix when present.
            out = str(spawned["output_dir"])
            remote = out.split("/models/", 1)[-1] if "/models/" in out else out
        elif remote_prefix_override:
            remote = f"{remote_prefix_override}/{session_id}"
        else:
            remote = session_volume_remote(session_id, launch_id=launch_id)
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
            # Mock trees use MOCK- run ids; production uses canonical run ids.
            expected_run = (
                None if allow_mock_artifacts else _run_id_for_session(session_id)
            )
            integrity = verify_checkpoint_integrity(
                dest,
                expected_run_id=expected_run,
                expected_execution_sha=expected_execution_sha,
                require_complete=True,
            )
            integrity["binding"] = json.loads(
                (dest / "checkpoint.json").read_text(encoding="utf-8")
            ).get("binding")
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
    provenance = _assert_production_extractor_bindings(
        sessions, allow_mock_artifacts=allow_mock_artifacts
    )
    return {
        "ok": True,
        "dest_root": str(dest_root),
        "sessions": sessions,
        "genuine_artifacts": provenance["genuine_artifacts"],
        "synthetic": provenance["synthetic"],
        "extractor_provenance": provenance,
        "contacted_modal": bool(backend.contacted_modal),
    }


def load_retrieved_session_activations(
    output_root: Path,
    *,
    require_integrity: bool = True,
    expected_execution_sha: str | None = None,
    allow_mock_artifacts: bool = False,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Load A/B activations from retrieved session dirs; return (acts, meta)."""
    if not expected_execution_sha:
        raise PreflightError(
            "load_retrieved_session_activations requires expected_execution_sha"
        )
    output_root = Path(output_root)
    out: dict[str, dict[str, np.ndarray]] = {}
    bindings: dict[str, dict[str, Any]] = {}
    for session_id, key in (
        (PROPOSED_SESSION_A, "session_a"),
        (PROPOSED_SESSION_B, "session_b"),
    ):
        directory = output_root / session_id
        expected_run = None if allow_mock_artifacts else _run_id_for_session(session_id)
        if require_integrity:
            verify_checkpoint_integrity(
                directory,
                expected_run_id=expected_run,
                expected_execution_sha=expected_execution_sha,
                require_complete=True,
            )
        ckpt = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
        binding = ckpt.get("binding") or {}
        bindings[session_id] = binding
        kind = binding.get("extractor_kind")
        if not allow_mock_artifacts and kind != PRODUCTION_EXTRACTOR_KIND:
            raise PreflightError(
                f"{session_id}: extractor_kind {kind!r} refused in production "
                "(IER-01-F5)"
            )
        completed = list(ckpt.get("completed_ids") or [])
        if len(completed) != PILOT_N_RECORDS:
            raise PreflightError(
                f"{session_id} has {len(completed)} activations; need {PILOT_N_RECORDS}"
            )
        inits = set((binding.get("record_init_ids") or {}).values())
        if binding.get("model_init_id"):
            inits.add(binding["model_init_id"])
        if len(inits) > 1:
            raise PreflightError(
                f"{session_id}: mixed model_init_id values {sorted(inits)}"
            )
        acts: dict[str, np.ndarray] = {}
        for rid in completed:
            path = directory / f"{rid}.npy"
            acts[rid] = assert_activation_tensor(np.load(path), record_id=rid)
        out[key] = acts
    if not allow_mock_artifacts:
        assert_independent_session_bindings(
            bindings[PROPOSED_SESSION_A], bindings[PROPOSED_SESSION_B]
        )
    synthetic = any(
        b.get("extractor_kind") != EXTRACTOR_KIND_PATH_C_REMOTE
        for b in bindings.values()
    )
    return out, {
        "bindings": bindings,
        "synthetic": synthetic,
        "genuine_retrieved_activations": not synthetic,
    }


def analyze_retrieved_activations(
    root: Path,
    *,
    activations_root: Path,
    n_bootstrap: int = N_BOOTSTRAP,
    expected_execution_sha: str | None = None,
    allow_synthetic: bool = False,
    allow_mock_artifacts: bool = False,
    allow_test_bootstrap: bool = False,
    retrieve_manifest: Path | dict[str, Any] | None = None,
    analysis_implementation_sha: str | None = None,
) -> dict[str, Any]:
    """Scientific analysis over genuine retrieved activations.

    Production defaults to frozen ``N_BOOTSTRAP`` (2000). Smaller bootstrap
    counts require ``allow_test_bootstrap=True`` (test-only).

    Remote workers must pass ``analysis_implementation_sha`` from the launcher's
    verified clean commit; do not invent a SHA on a git-less Modal image.
    """
    from routerinterp.execution.provenance import require_verified_git_sha
    from routerinterp.representations.t011_r2.integrity import (
        verify_activation_integrity_against_manifest,
    )
    from routerinterp.representations.t011_r2.spec import (
        EVIDENCE_DIRNAME,
        EXECUTION_SHA_T011_R2_B,
        PAIRED_EXTRACTION_DIRNAME,
    )

    if allow_synthetic:
        raise PreflightError(
            "production analyze_retrieved_activations refuses allow_synthetic; "
            "do not default scientific analysis to synthetic data"
        )
    if not expected_execution_sha:
        raise PreflightError("analyze requires expected_execution_sha (IER-01-F5)")
    if int(n_bootstrap) != int(N_BOOTSTRAP) and not allow_test_bootstrap:
        raise PreflightError(
            f"production analysis requires n_bootstrap={N_BOOTSTRAP}; "
            f"got {n_bootstrap} (IER-01-F2)"
        )
    if analysis_implementation_sha:
        sha = str(analysis_implementation_sha).strip().lower()
        if len(sha) != 40 or any(ch not in "0123456789abcdef" for ch in sha):
            raise PreflightError(
                "analysis_implementation_sha must be a verified 40-char git SHA"
            )
        analysis_implementation_sha = sha
    else:
        analysis_implementation_sha, _tree = require_verified_git_sha(
            allow_dirty=True
        )
    activation_integrity = None
    if not allow_mock_artifacts:
        if retrieve_manifest is None:
            retrieve_manifest = (
                Path(root)
                / "execution_records"
                / EVIDENCE_DIRNAME
                / PAIRED_EXTRACTION_DIRNAME
                / "retrieve.json"
            )
        activation_integrity = verify_activation_integrity_against_manifest(
            activations_root=activations_root,
            retrieve_manifest=retrieve_manifest,
            expected_execution_sha=expected_execution_sha or EXECUTION_SHA_T011_R2_B,
        )
        if not activation_integrity.get("ok"):
            raise PreflightError(
                "activation integrity against committed retrieve manifest failed "
                "(R2-F5)"
            )
    rows = load_pilot_extraction_rows(root)
    historical = load_historical_pilot_activations(root)
    retrieved, provenance = load_retrieved_session_activations(
        activations_root,
        require_integrity=True,
        expected_execution_sha=expected_execution_sha,
        allow_mock_artifacts=allow_mock_artifacts,
    )
    if provenance["synthetic"] and not allow_mock_artifacts:
        raise PreflightError(
            "retrieved activations are synthetic/mock; production analyze refused"
        )
    activations = {
        "historical": historical["activations"],
        "session_a": retrieved["session_a"],
        "session_b": retrieved["session_b"],
    }
    identity_gate = verify_identical_ids_and_texts(rows, activations)
    frozen = None
    frozen_status = "loaded"
    try:
        frozen = load_frozen_full_directions(root)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        frozen = None
        frozen_status = f"unavailable:{type(exc).__name__}:{exc}"
    analysis = run_reproducibility_analysis(
        record_ids=[str(r["record_id"]) for r in rows],
        topics=[
            str(r.get("pilot_topic") or r.get("topic_or_scenario_family")) for r in rows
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
        "synthetic": provenance["synthetic"],
        "genuine_retrieved_activations": provenance["genuine_retrieved_activations"],
        "identity_gate": identity_gate,
        "unified_decision": analysis["unified_decision"],
        "component_decisions": analysis["component_decisions"],
        "analysis": analysis,
        "n_bootstrap": int(n_bootstrap),
        "frozen_directions_status": frozen_status,
        "activations_root": str(activations_root),
        "execution_sha": str(expected_execution_sha),
        "analysis_implementation_sha": analysis_implementation_sha,
        "extraction_execution_sha": str(expected_execution_sha),
        "activation_integrity": activation_integrity,
        "extractor_provenance": {
            sid: {
                "extractor_kind": b.get("extractor_kind"),
                "container_id": b.get("container_id"),
                "model_init_id": b.get("model_init_id"),
                "execution_sha": b.get("execution_sha"),
            }
            for sid, b in provenance["bindings"].items()
        },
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
    artifact_dir: Path | None = None,
    billing: dict[str, Any] | None = None,
    require_artifacts: bool = False,
    require_clean_tree: bool = True,
    append_ledger: bool = True,
    run_id: str | None = None,
    require_committed_extraction_seal: bool = False,
) -> dict[str, Any]:
    """Record actual execution status, spend, provenance, and science results.

    IER-01-F4 residuals: stage-hash verification (not tautological re-read),
    cross-artifact consistency, mandatory billing for GPU jobs, and ledger
    append of measured cost.
    """
    from routerinterp.representations.t011_r2.closeout import (
        append_measured_cost_to_ledger,
        assert_closeout_consistency,
        default_closeout_run_id,
        gpu_jobs_executed_from_launch,
        require_billing_for_gpu_jobs,
        verify_closeout_artifact_seals,
    )

    if require_clean_tree and working_tree == "dirty":
        raise PreflightError("closeout refuses dirty working tree (IER-01-F4)")
    stage_hash_report = None
    consistency = None
    if require_artifacts:
        if not artifact_dir:
            raise PreflightError("closeout requires artifact_dir")
        artifact_dir = Path(artifact_dir)
        # Git-committed 530dab1 seal for historical extraction when matched;
        # analyze always sealed at runtime (R2-F2). CPU analysis production
        # closeout prohibits the runtime reseal fallback.
        stage_hash_report = verify_closeout_artifact_seals(
            artifact_dir,
            require_committed_extraction_seal=require_committed_extraction_seal,
        )
        # Load canonical payloads from sealed files (CLI must not bypass hashes).
        launch = json.loads(
            (artifact_dir / "launch.json").read_text(encoding="utf-8")
        )
        monitor = json.loads(
            (artifact_dir / "monitor.json").read_text(encoding="utf-8")
        )
        retrieve = json.loads(
            (artifact_dir / "retrieve.json").read_text(encoding="utf-8")
        )
        analyze = json.loads(
            (artifact_dir / "analyze.json").read_text(encoding="utf-8")
        )
    gpu_jobs_executed = gpu_jobs_executed_from_launch(launch)
    if require_artifacts and gpu_jobs_executed:
        consistency = assert_closeout_consistency(
            launch=launch or {},
            monitor=monitor or {},
            retrieve=retrieve or {},
            analyze=analyze or {},
        )
    launch_app_id = (consistency or {}).get("app_id") or (
        (launch or {}).get("app_id") or (launch or {}).get("launch_id")
    )
    billing_gate = require_billing_for_gpu_jobs(
        gpu_jobs_executed=gpu_jobs_executed,
        billing=billing,
        launch_app_id=str(launch_app_id) if launch_app_id else None,
    )
    measured = float(expenditure_usd)
    if billing and billing.get("measured_usd") is not None:
        measured = float(billing["measured_usd"])
    ledger_append = None
    if append_ledger and gpu_jobs_executed:
        ledger_append = append_measured_cost_to_ledger(
            run_id=run_id or default_closeout_run_id(launch),
            amount_usd=measured,
        )
    return {
        "task": TASK_ID,
        "git_commit_sha": git_commit_sha,
        "working_tree": working_tree,
        "gpu_jobs_executed": gpu_jobs_executed,
        "launch_refused": bool(launch and launch.get("refused")),
        "monitor_ok": bool(monitor and monitor.get("ok")),
        "monitor_status": (monitor or {}).get("status"),
        "verified_termination": (monitor or {}).get("verified_termination"),
        "retrieve_ok": bool(retrieve and retrieve.get("ok")),
        "retrieve_genuine": bool(retrieve and retrieve.get("genuine_artifacts")),
        "analyze_ok": bool(analyze and analyze.get("ok")),
        "analyze_synthetic": bool(analyze and analyze.get("synthetic")),
        "n_bootstrap": (analyze or {}).get("n_bootstrap"),
        "unified_decision": (analyze or {}).get("unified_decision"),
        "component_decisions": (analyze or {}).get("component_decisions"),
        "expenditure_usd": measured,
        "billing": billing,
        "billing_gate": billing_gate,
        "stage_hashes": stage_hash_report,
        "consistency": consistency,
        "ledger_append": ledger_append,
        "ceiling_usd": PILOT_PLANNING_CEILING_USD,
        "artifact_dir": str(artifact_dir) if artifact_dir else None,
        "recorded_at_unix": time.time(),
        "stop_for_independent_audit": True,
    }
