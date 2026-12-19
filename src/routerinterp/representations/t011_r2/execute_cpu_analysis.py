"""Executable Modal CPU analysis path for T011-R2-D-R2.

Resolves D-R1 execution blockers: packages historical activations, binds remote
provenance to a verified clean git SHA, propagates CPU worker authorization
correctly, and implements detached launch → function-call poll → continuous
watchdog → verified termination → output retrieve → billing reconciliation.

Paid/genuine Modal launch remains fail-closed until ``CPU_ANALYSIS_AUTHORIZED``
and research-lead verification. Local/authorized-branch exercises use synthetic
fixtures and mocked Modal only ($0).
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.representations.t011_r2.authorization import (
    build_auth_payload,
    cpu_analysis_execution_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.closeout import (
    append_measured_cost_to_ledger,
    match_extraction_against_committed_seal,
    write_stage_artifact,
)
from routerinterp.representations.t011_r2.cpu_analysis_prep import (
    analysis_cpu_resource_spec,
    projected_analysis_cpu_envelope,
)
from routerinterp.representations.t011_r2.integrity import (
    verify_activation_integrity_against_manifest,
)
from routerinterp.representations.t011_r2.lifecycle import (
    _verified_termination,
    analyze_retrieved_activations,
)
from routerinterp.representations.t011_r2.safeguards import ExpenditureWatchdog
from routerinterp.representations.t011_r2.spec import (
    ANALYSIS_CPU_APP_NAME,
    ANALYSIS_CPU_OUTPUT_MOUNT,
    ANALYSIS_CPU_OUTPUT_VOLUME_REMOTE,
    ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
    ANALYSIS_CPU_RUN_ID,
    ANALYSIS_CPU_VOLUME_REMOTE,
    ANALYSIS_CPU_WATCHDOG_SECONDS,
    BASELINE,
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    EVIDENCE_DIRNAME,
    EXECUTION_SHA_T011_R2_B,
    GPU_EXECUTION_AUTHORIZED,
    HISTORICAL_ACTIVATIONS_IMAGE_RELPATH,
    LIFETIME_PROJECT_PLANNING_TARGET_USD,
    MODELS_VOLUME_NAME,
    N_BOOTSTRAP,
    N_ITERATIONS,
    PAIRED_EXTRACTION_DIRNAME,
    PAIRED_EXTRACTION_SEAL_COMMIT,
    PARENT_EVIDENCE_DIRNAME,
    PATH_C_ACTIVATIONS_MOUNT_ROOT,
    PATH_C_ACTIVATIONS_VOLUME_REMOTE,
    PATH_C_EXTRACTION_APP_ID,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROJECT_CUMULATIVE_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import (
    VOLUME_MOUNT,
    modal_volume_get_directory,
    poll_function_call,
    stop_and_verify_app,
)

StopFn = Callable[[str], dict[str, Any]]
PollCallFn = Callable[[str, float | None], dict[str, Any]]
RetrieveFn = Callable[[str, Path], dict[str, Any]]


class CpuAnalysisModalBackend(Protocol):
    """Mockable Modal surface for the authorized CPU analysis workflow."""

    contacted_modal: bool

    def launch(
        self, payload: dict[str, Any], *, git_commit_sha: str
    ) -> dict[str, Any]: ...

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> dict[str, Any]: ...

    def stop_app(self, app_id: str) -> dict[str, Any]: ...

    def retrieve_outputs(self, remote: str, dest: Path) -> dict[str, Any]: ...


def path_c_volume_paths() -> dict[str, Any]:
    """Explicit remote volume paths for preserved Path-C activations."""
    sessions = {
        PROPOSED_SESSION_A: {
            "volume_remote": f"{PATH_C_ACTIVATIONS_VOLUME_REMOTE}/{PROPOSED_SESSION_A}",
            "output_dir": f"{PATH_C_ACTIVATIONS_MOUNT_ROOT}/{PROPOSED_SESSION_A}",
        },
        PROPOSED_SESSION_B: {
            "volume_remote": f"{PATH_C_ACTIVATIONS_VOLUME_REMOTE}/{PROPOSED_SESSION_B}",
            "output_dir": f"{PATH_C_ACTIVATIONS_MOUNT_ROOT}/{PROPOSED_SESSION_B}",
        },
    }
    return {
        "models_volume": MODELS_VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "path_c_extraction_app_id": PATH_C_EXTRACTION_APP_ID,
        "activations_volume_remote": PATH_C_ACTIVATIONS_VOLUME_REMOTE,
        "activations_mount_root": PATH_C_ACTIVATIONS_MOUNT_ROOT,
        "analysis_output_volume_remote": ANALYSIS_CPU_OUTPUT_VOLUME_REMOTE,
        "analysis_output_mount": ANALYSIS_CPU_OUTPUT_MOUNT,
        "sessions": sessions,
    }


def require_cpu_analysis_authorization() -> None:
    if GPU_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "CPU analysis refuses launch while GPU_EXECUTION_AUTHORIZED is True"
        )
    if not CPU_ANALYSIS_AUTHORIZED:
        raise PreflightError(
            "T011-R2 Modal CPU analysis is not authorized "
            "(CPU_ANALYSIS_AUTHORIZED=False; stop for research-lead verification)"
        )
    if not cpu_analysis_execution_permitted():
        raise PreflightError(
            f"{CPU_ANALYSIS_EXECUTE_ENV}=1 required for paid Modal CPU analysis"
        )


def packaging_manifest(root: Path | None = None) -> dict[str, Any]:
    """Declare files and remote volume inputs required for remote CPU analysis."""
    root = Path(root or repo_root())
    pe = root / "execution_records" / EVIDENCE_DIRNAME / PAIRED_EXTRACTION_DIRNAME
    historical_primary = (
        root / HISTORICAL_ACTIVATIONS_IMAGE_RELPATH / "extraction" / "primary"
    )
    required = [
        pe / "launch.json",
        pe / "monitor.json",
        pe / "retrieve.json",
        pe / "artifact_hashes.json",
        pe / "billing_post_run.json",
        root / "execution_records" / PARENT_EVIDENCE_DIRNAME / "directions.json",
        root / "execution_records" / EVIDENCE_DIRNAME / "sample_pilot.json",
        root / "tests" / "fixtures" / "t011_r2_pilot_discovery_rows.json",
    ]
    present: dict[str, Any] = {}
    missing: list[str] = []
    for path in required:
        rel = str(path.relative_to(root))
        if path.is_file():
            present[rel] = {"bytes": path.stat().st_size, "ok": True}
        else:
            missing.append(rel)
            present[rel] = {"ok": False}

    historical_ok = historical_primary.is_dir()
    historical_count = 0
    if historical_ok:
        historical_count = sum(
            1 for p in historical_primary.glob("ep-*.json") if p.is_file()
        )
        if historical_count < PILOT_N_RECORDS:
            historical_ok = False
            missing.append(
                f"{HISTORICAL_ACTIVATIONS_IMAGE_RELPATH}/extraction/primary "
                f"(need>={PILOT_N_RECORDS} ep-*.json, found {historical_count})"
            )
    else:
        missing.append(f"{HISTORICAL_ACTIVATIONS_IMAGE_RELPATH}/extraction/primary")
    present[f"{HISTORICAL_ACTIVATIONS_IMAGE_RELPATH}/extraction/primary"] = {
        "ok": historical_ok,
        "n_ep_json": historical_count,
        "required_pilot_records": PILOT_N_RECORDS,
    }

    volumes = path_c_volume_paths()
    return {
        "ok": not missing,
        "missing": missing,
        "files": present,
        "volume_inputs": {
            "models_volume": volumes["models_volume"],
            "volume_mount": volumes["volume_mount"],
            "path_c_extraction_app_id": volumes["path_c_extraction_app_id"],
            "activations_volume_remote": volumes["activations_volume_remote"],
            "activations_mount_root": volumes["activations_mount_root"],
            "session_volume_remotes": {
                sid: meta["volume_remote"] for sid, meta in volumes["sessions"].items()
            },
            "session_mount_dirs": {
                sid: meta["output_dir"] for sid, meta in volumes["sessions"].items()
            },
            "analysis_output_volume_remote": volumes["analysis_output_volume_remote"],
            "analysis_output_mount": volumes["analysis_output_mount"],
            "analysis_cpu_volume_remote": ANALYSIS_CPU_VOLUME_REMOTE,
        },
        "image_dependencies": [
            "src/",
            "configs/",
            "pyproject.toml",
            HISTORICAL_ACTIVATIONS_IMAGE_RELPATH + "/",
            "execution_records/t011_r1/directions.json",
            "execution_records/t011_r2/paired_extraction/"
            "{launch,monitor,retrieve,artifact_hashes,billing_post_run}.json",
            "execution_records/t011_r2/sample_pilot.json",
            "tests/fixtures/t011_r2_pilot_discovery_rows.json",
        ],
        "paired_extraction_seal_commit": PAIRED_EXTRACTION_SEAL_COMMIT,
        "extraction_execution_sha": EXECUTION_SHA_T011_R2_B,
        "historical_activations_packaged": historical_ok,
    }


def preflight_cpu_analysis(
    *,
    already_spent_t011_r2_usd: float | None = None,
    already_spent_t011_family_usd: float | None = None,
    require_clean_tree: bool = False,
) -> dict[str, Any]:
    """Envelope and dual-ceiling checks; does not authorize spend."""
    from routerinterp.representations.t011_r2.expenditure import (
        expenditure_separation_report,
        load_archived_billing_unique,
    )

    envelope = projected_analysis_cpu_envelope()
    projected = float(envelope["projected_usd"]["conservative_envelope_usd"])
    if abs(projected - float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD)) > 1e-9:
        if projected > float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD):
            raise PreflightError(
                f"CPU analysis envelope ${projected:.4f} exceeds approved "
                f"${ANALYSIS_CPU_PROJECTED_ENVELOPE_USD:.2f}"
            )
    packaging = packaging_manifest()
    if not packaging["ok"]:
        raise PreflightError(
            "CPU analysis packaging incomplete: " + ", ".join(packaging["missing"])
        )
    unique = load_archived_billing_unique()
    sep = expenditure_separation_report(billing_unique=unique)
    r2_spent = float(
        already_spent_t011_r2_usd
        if already_spent_t011_r2_usd is not None
        else sep["t011_r2_attributable_usd"]["already_spent_usd"]
    )
    family_spent = float(
        already_spent_t011_family_usd
        if already_spent_t011_family_usd is not None
        else sep["t011_family_attributable_usd"]["already_spent_usd"]
    )
    if r2_spent + projected > float(PILOT_PLANNING_CEILING_USD):
        raise PreflightError(
            f"T011-R2 cumulative ${r2_spent + projected:.4f} would exceed "
            f"${PILOT_PLANNING_CEILING_USD:.2f}"
        )
    if family_spent + projected > float(PROJECT_CUMULATIVE_CEILING_USD):
        raise PreflightError(
            f"T011 family cumulative ${family_spent + projected:.4f} would exceed "
            f"${PROJECT_CUMULATIVE_CEILING_USD:.2f}"
        )
    sha, tree = require_verified_git_sha(allow_dirty=not require_clean_tree)
    return {
        "ok": True,
        "task": TASK_ID,
        "git_commit_sha": sha,
        "working_tree": tree,
        "envelope": envelope,
        "projected_envelope_usd": projected,
        "approved_envelope_usd": float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD),
        "t011_r2_already_spent_usd": r2_spent,
        "t011_family_already_spent_usd": family_spent,
        "ceilings": {
            "t011_r2_usd": float(PILOT_PLANNING_CEILING_USD),
            "t011_family_usd": float(PROJECT_CUMULATIVE_CEILING_USD),
            "lifetime_planning_target_usd": float(LIFETIME_PROJECT_PLANNING_TARGET_USD),
            "lifetime_is_auto_termination": False,
        },
        "packaging": packaging,
        "path_c_volume_paths": path_c_volume_paths(),
        "cpu_analysis_authorized": bool(CPU_ANALYSIS_AUTHORIZED),
        "gpu_execution_authorized": bool(GPU_EXECUTION_AUTHORIZED),
        "paid_execution_permitted": cpu_analysis_execution_permitted(),
        "resource_spec": {
            "cpu_cores": analysis_cpu_resource_spec().cpu_cores,
            "memory_gib": analysis_cpu_resource_spec().memory_gib,
            "gpu": None,
            "max_runtime_seconds": analysis_cpu_resource_spec().max_runtime_seconds,
            "watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
        },
        "n_bootstrap": N_BOOTSTRAP,
        "require_clean_tree": require_clean_tree,
        "stop_at_authorization_gate": not CPU_ANALYSIS_AUTHORIZED,
    }


def stage_cpu_analysis_artifacts(
    dest: Path,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Copy committed extraction manifests into an artifact dir for 530dab1 bind."""
    root = Path(root or repo_root())
    pe = root / "execution_records" / EVIDENCE_DIRNAME / PAIRED_EXTRACTION_DIRNAME
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for name in (
        "launch.json",
        "monitor.json",
        "retrieve.json",
        "artifact_hashes.json",
    ):
        src = pe / name
        if not src.is_file():
            raise PreflightError(f"missing paired extraction artifact: {src}")
        shutil.copyfile(src, dest / name)
        copied[name] = str(dest / name)
    seal = match_extraction_against_committed_seal(dest)
    if not seal["matched"]:
        raise PreflightError(
            "staged launch/monitor/retrieve do not match committed 530dab1 seal"
        )
    return {
        "ok": True,
        "dest": str(dest),
        "copied": copied,
        "extraction_seal": seal,
        "require_committed_extraction_seal": True,
    }


def build_remote_analysis_payload(
    *,
    git_commit_sha: str,
    auth: dict[str, Any],
    allow_synthetic_fixture: bool = False,
    n_bootstrap: int | None = None,
    allow_test_bootstrap: bool = False,
    activations_mount_root: str | None = None,
    artifact_mount_dir: str | None = None,
    repo_root_remote: str = "/root",
) -> dict[str, Any]:
    """Payload bound to remote volume mount paths and launcher provenance SHA."""
    volumes = path_c_volume_paths()
    activations = activations_mount_root or volumes["activations_mount_root"]
    artifacts = artifact_mount_dir or (
        f"{volumes['analysis_output_mount']}/{ANALYSIS_CPU_RUN_ID}"
    )
    return {
        **auth,
        "repo_root": repo_root_remote,
        "activations_root": activations,
        "artifact_dir": artifacts,
        "activations_volume_remote": volumes["activations_volume_remote"],
        "artifact_volume_remote": (
            f"{volumes['analysis_output_volume_remote']}/{ANALYSIS_CPU_RUN_ID}"
        ),
        "expected_execution_sha": EXECUTION_SHA_T011_R2_B,
        "analysis_implementation_sha": git_commit_sha,
        "n_bootstrap": int(n_bootstrap if n_bootstrap is not None else N_BOOTSTRAP),
        "allow_synthetic_fixture": bool(allow_synthetic_fixture),
        "allow_test_bootstrap": bool(allow_test_bootstrap),
        "path_c_extraction_app_id": PATH_C_EXTRACTION_APP_ID,
        "session_mount_dirs": {
            sid: meta["output_dir"] for sid, meta in volumes["sessions"].items()
        },
    }


def run_remote_cpu_analysis_body(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Modal worker body: integrity → analyze → seal → persist metadata.

    Production requires authorization. Synthetic/mock payloads are refused unless
    ``allow_synthetic_fixture`` is explicitly set (local smoke only).
    Provenance SHA must come from the launcher payload (verified clean commit).
    """
    from routerinterp.representations.t011.io import refuse_test_path_open

    refuse_test_path_open()
    allow_synthetic = bool(payload.get("allow_synthetic_fixture"))
    if not allow_synthetic:
        verify_worker_authorization(payload)
    root = Path(str(payload.get("repo_root") or "/root"))
    activations_root = Path(str(payload["activations_root"]))
    artifact_dir = Path(str(payload["artifact_dir"]))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    expected_execution_sha = str(
        payload.get("expected_execution_sha") or EXECUTION_SHA_T011_R2_B
    )
    analysis_implementation_sha = str(
        payload.get("analysis_implementation_sha")
        or payload.get("git_commit_sha")
        or ""
    ).strip()
    if not analysis_implementation_sha:
        raise PreflightError(
            "remote CPU analysis requires analysis_implementation_sha from "
            "launcher verified clean commit (refusing fabricated/local git SHA)"
        )
    retrieve_manifest: Path | dict[str, Any] | None = payload.get(
        "retrieve_manifest"
    )
    if retrieve_manifest is None:
        retrieve_manifest = (
            root
            / "execution_records"
            / EVIDENCE_DIRNAME
            / PAIRED_EXTRACTION_DIRNAME
            / "retrieve.json"
        )
    elif not isinstance(retrieve_manifest, dict):
        retrieve_manifest = Path(str(retrieve_manifest))

    if allow_synthetic:
        integrity = {
            "ok": False,
            "synthetic_fixture": True,
            "scientific_statistics_computed": False,
            "note": (
                "integrity against committed retrieve skipped for synthetic smoke"
            ),
        }
    else:
        integrity = verify_activation_integrity_against_manifest(
            activations_root=activations_root,
            retrieve_manifest=retrieve_manifest,
            expected_execution_sha=expected_execution_sha,
        )
        if not integrity.get("ok"):
            raise PreflightError(
                "remote activation integrity failed (CPU analysis)"
            )

    analyze = analyze_retrieved_activations(
        root,
        activations_root=activations_root,
        n_bootstrap=int(payload.get("n_bootstrap") or N_BOOTSTRAP),
        expected_execution_sha=expected_execution_sha,
        allow_mock_artifacts=allow_synthetic,
        allow_test_bootstrap=bool(payload.get("allow_test_bootstrap")),
        retrieve_manifest=None if allow_synthetic else retrieve_manifest,
        analysis_implementation_sha=analysis_implementation_sha,
    )
    seal = write_stage_artifact(artifact_dir, "analyze", analyze)
    integrity_path = artifact_dir / "activation_integrity.json"
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    volumes = path_c_volume_paths()
    return {
        "ok": True,
        "synthetic": bool(analyze.get("synthetic")),
        "genuine_retrieved_activations": analyze.get(
            "genuine_retrieved_activations"
        ),
        "execution_sha": analyze.get("execution_sha"),
        "analysis_implementation_sha": analyze.get("analysis_implementation_sha"),
        "n_bootstrap": analyze.get("n_bootstrap"),
        "unified_decision": analyze.get("unified_decision"),
        "component_decisions": analyze.get("component_decisions"),
        "activation_integrity": integrity,
        "stage_seal": {
            "stage": "analyze",
            "sha256": seal["sha256"],
            "path": seal["path"],
        },
        "artifact_dir": str(artifact_dir),
        "activations_root": str(activations_root),
        "activations_volume_remote": volumes["activations_volume_remote"],
        "artifact_volume_remote": payload.get("artifact_volume_remote"),
        "volume_remote_prefix": ANALYSIS_CPU_VOLUME_REMOTE,
        "allow_synthetic_fixture": allow_synthetic,
    }


def monitor_cpu_analysis_until_termination(
    *,
    app_id: str,
    function_call_id: str,
    projected_envelope_usd: float,
    already_spent_usd: float = 0.0,
    stop_fn: StopFn | None = None,
    poll_call_fn: PollCallFn | None = None,
    max_polls: int = 1_000_000,
    poll_sleep_seconds: float = 1.0,
    launched_at_unix: float | None = None,
) -> dict[str, Any]:
    """Continuous watchdog + function-call poll + verified termination.

    Termination is accepted only when the function call reports completion and
    stop evidence is verified for the matching ``app_id``.
    """
    from routerinterp.representations.t011_r2.safeguards import CancelToken

    stop = stop_fn or stop_and_verify_app
    poll_call = poll_call_fn or (
        lambda call_id, timeout_seconds=None: poll_function_call(
            call_id, timeout_seconds=timeout_seconds
        )
    )
    cancel = CancelToken()
    if launched_at_unix is not None:
        elapsed_since_launch = max(0.0, time.time() - float(launched_at_unix))
        remaining_budget = max(
            1.0, float(ANALYSIS_CPU_WATCHDOG_SECONDS) - elapsed_since_launch
        )
    else:
        remaining_budget = float(ANALYSIS_CPU_WATCHDOG_SECONDS)

    def _stop() -> dict[str, Any]:
        cancel.cancel("cpu_analysis_watchdog_stop")
        evidence = stop(app_id)
        if not _verified_termination(evidence, app_id=app_id):
            return {
                **(evidence if isinstance(evidence, dict) else {}),
                "verified": False,
                "app_id": evidence.get("app_id")
                if isinstance(evidence, dict)
                else None,
            }
        return evidence

    expenditure = ExpenditureWatchdog(
        projected_envelope_usd=float(projected_envelope_usd),
        already_spent_usd=float(already_spent_usd),
        ceiling_usd=float(PILOT_PLANNING_CEILING_USD),
        cancel_token=cancel,
        on_trip=lambda _reason: _stop(),
    )
    agg = AggregateWatchdog(
        limit_seconds=remaining_budget,
        stop_fn=_stop,
    )
    if launched_at_unix is not None:
        agg.started_at = time.monotonic() - max(
            0.0, time.time() - float(launched_at_unix)
        )
    else:
        agg.start()
    poller = agg.start_background_poller(interval_seconds=1.0)
    status: dict[str, Any] = {
        "status": "running",
        "app_id": app_id,
        "function_call_id": function_call_id,
    }
    call_result: dict[str, Any] | None = None
    stop_evidence: dict[str, Any] = {}
    ok = False
    error: str | None = None
    try:
        agg.mark_stage("cpu_analysis.monitor_start")
        expenditure.record(0.0, stage="cpu_analysis.monitor_start")
        for i in range(max_polls):
            if cancel.cancelled:
                raise PreflightError(cancel.reason or "cancel_requested")
            agg.mark_stage(f"cpu_analysis.poll.{i}")
            agg.raise_if_failed()
            remaining = agg.remaining()
            raw = poll_call(function_call_id, remaining)
            if not isinstance(raw, dict):
                raw = {"status": "completed", "result": raw, "app_id": app_id}
            status = dict(raw)
            status.setdefault("app_id", app_id)
            status.setdefault("function_call_id", function_call_id)
            call_status = str(status.get("status") or "").lower()
            if call_status in {"completed", "success", "succeeded"}:
                call_result = status
                break
            if call_status in {"failed", "error", "stopped", "cancelled"}:
                raise PreflightError(
                    f"CPU analysis function call ended with status={call_status!r}"
                )
            if poll_sleep_seconds > 0:
                time.sleep(min(poll_sleep_seconds, max(0.01, remaining)))
        else:
            raise PreflightError("CPU analysis poll exhausted without completion")

        expenditure.record(
            float(projected_envelope_usd), stage="cpu_analysis.sessions_terminated"
        )
        stop_evidence = stop(app_id)
        if not _verified_termination(stop_evidence, app_id=app_id):
            stop_evidence = _stop()
        if not _verified_termination(stop_evidence, app_id=app_id):
            raise PreflightError(
                f"termination not verified for app_id={app_id!r}: {stop_evidence}"
            )
        completed = str(status.get("status") or "").lower() in {
            "completed",
            "success",
            "succeeded",
        }
        if not completed:
            raise PreflightError(
                "refusing termination acceptance without function-call completion"
            )
        agg.mark_stage("cpu_analysis.app_stop_verified")
        ok = True
    except BaseException as exc:
        try:
            stop_evidence = stop(app_id)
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
        ok = False
        error = f"{type(exc).__name__}: {exc}"
        try:
            agg.mark_stage("cpu_analysis.monitor_failed", detail=error)
        except Exception:  # noqa: BLE001
            pass
    finally:
        agg.stop_background_poller(poller)

    verified = _verified_termination(stop_evidence, app_id=app_id)
    completed = str(status.get("status") or "").lower() in {
        "completed",
        "success",
        "succeeded",
    }
    return {
        "ok": bool(ok and verified and completed),
        "app_id": app_id,
        "function_call_id": function_call_id,
        "status": status.get("status"),
        "call_result": call_result,
        "verified_termination": verified,
        "completion_verified": completed,
        "app_id_matched": (
            str(stop_evidence.get("app_id")) == str(app_id)
            if stop_evidence.get("app_id") is not None
            else False
        ),
        "stop_evidence": stop_evidence,
        "watchdog_stages": list(agg.stages),
        "expenditure_watchdog_events": list(expenditure.events),
        "aggregate_watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
        "aggregate_limit_seconds_effective": remaining_budget,
        "error": error,
        "cancel_reason": cancel.reason,
    }


def retrieve_cpu_analysis_outputs(
    *,
    dest: Path,
    remote: str | None = None,
    retrieve_fn: RetrieveFn | None = None,
) -> dict[str, Any]:
    """Download analysis outputs from the Modal volume (explicit remote path)."""
    remote_path = remote or (
        f"{ANALYSIS_CPU_OUTPUT_VOLUME_REMOTE}/{ANALYSIS_CPU_RUN_ID}"
    )
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    getter = retrieve_fn or (
        lambda rem, d: modal_volume_get_directory(rem, d)
    )
    result = getter(remote_path, dest)
    return {
        "ok": True,
        "remote": remote_path,
        "dest": str(dest),
        "models_volume": MODELS_VOLUME_NAME,
        "retrieve": result,
        "contacted_modal": retrieve_fn is None,
    }


def reconcile_cpu_analysis_billing(
    *,
    app_id: str,
    measured_usd: float,
    source: str = "modal_workspace_billing_export",
    run_id: str = ANALYSIS_CPU_RUN_ID,
) -> dict[str, Any]:
    """Consume the launch reservation with measured spend (matching app_id)."""
    billing = {
        "source": source,
        "measured_usd": float(measured_usd),
        "app_id": app_id,
        "run_id": run_id,
    }
    ledger = append_measured_cost_to_ledger(
        run_id=run_id, amount_usd=float(measured_usd)
    )
    return {
        "ok": True,
        "billing": billing,
        "ledger": ledger,
        "app_id": app_id,
        "reserved_envelope_usd": float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD),
    }


class ProductionCpuAnalysisBackend:
    """Live Modal backend for authorized CPU analysis (not used under $0)."""

    contacted_modal = True

    def launch(
        self, payload: dict[str, Any], *, git_commit_sha: str
    ) -> dict[str, Any]:
        del git_commit_sha  # already bound into payload
        from modal_jobs.t011_r2_cpu_analysis import build_app

        app = build_app()
        with app.run(detach=True):
            app_id = getattr(app, "app_id", None) or getattr(app, "_app_id", None)
            call = app.analyze_preserved_activations.spawn(payload)
            call_id = getattr(call, "object_id", None) or str(call)
        return {
            "ok": True,
            "detached": True,
            "app_id": app_id,
            "function_call_id": call_id,
            "app_name": ANALYSIS_CPU_APP_NAME,
            "launched_at_unix": time.time(),
        }

    def poll_call(
        self, function_call_id: str, *, timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        result = poll_function_call(
            function_call_id, timeout_seconds=timeout_seconds
        )
        if isinstance(result, dict):
            out = dict(result)
            out.setdefault("status", "completed")
            return out
        return {"status": "completed", "result": result}

    def stop_app(self, app_id: str) -> dict[str, Any]:
        return stop_and_verify_app(app_id)

    def retrieve_outputs(self, remote: str, dest: Path) -> dict[str, Any]:
        return modal_volume_get_directory(remote, dest)


def launch_detached_cpu_analysis(
    *,
    already_spent_usd: float | None = None,
    backend: CpuAnalysisModalBackend | None = None,
) -> dict[str, Any]:
    """Paid detached Modal launch — refused until CPU analysis is authorized.

    Uses explicit remote volume mount paths (not local filesystem paths).
    Reserves the $2.50 envelope against refreshed expenditure before spawn.
    """
    require_cpu_analysis_authorization()
    preflight = preflight_cpu_analysis(
        already_spent_t011_r2_usd=already_spent_usd,
        require_clean_tree=True,
    )
    if preflight["working_tree"] != "clean":
        raise PreflightError("CPU analysis launch refuses dirty working tree")
    sha = str(preflight["git_commit_sha"])
    from routerinterp.representations.t011_r2.expenditure import reserve_t011_r2_launch

    reservation = reserve_t011_r2_launch(
        run_id=ANALYSIS_CPU_RUN_ID,
        amount_usd=float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD),
    )
    auth = build_auth_payload(
        git_commit_sha=sha,
        run_id=ANALYSIS_CPU_RUN_ID,
        paid_execution_authorized=True,
        cpu_analysis=True,
    )
    payload = build_remote_analysis_payload(
        git_commit_sha=sha,
        auth=auth,
        allow_synthetic_fixture=False,
        n_bootstrap=N_BOOTSTRAP,
    )
    backend = backend or ProductionCpuAnalysisBackend()
    launched = backend.launch(payload, git_commit_sha=sha)
    app_id = launched.get("app_id")
    call_id = launched.get("function_call_id")
    if not app_id or not call_id:
        raise PreflightError("detached CPU analysis launch missing app_id/call_id")
    return {
        "ok": True,
        "detached": True,
        "app_id": app_id,
        "function_call_id": call_id,
        "app_name": ANALYSIS_CPU_APP_NAME,
        "git_commit_sha": sha,
        "working_tree": "clean",
        "preflight": preflight,
        "reservation": reservation,
        "payload_keys": sorted(payload),
        "payload_volume_paths": {
            "activations_root": payload["activations_root"],
            "artifact_dir": payload["artifact_dir"],
            "activations_volume_remote": payload["activations_volume_remote"],
            "artifact_volume_remote": payload["artifact_volume_remote"],
        },
        "volume": MODELS_VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "launched_at_unix": float(launched.get("launched_at_unix") or time.time()),
        "contacted_modal": bool(getattr(backend, "contacted_modal", True)),
    }


def run_authorized_cpu_analysis_workflow(
    *,
    backend: CpuAnalysisModalBackend,
    retrieve_dest: Path,
    measured_usd: float,
    already_spent_usd: float | None = None,
    billing_source: str = "modal_workspace_billing_export",
) -> dict[str, Any]:
    """Full authorized path: reserve → launch → poll → stop → retrieve → bill.

    ``backend`` must be injected for $0 tests (mocked Modal). Production uses
    ``ProductionCpuAnalysisBackend`` only after authorization.
    """
    launch = launch_detached_cpu_analysis(
        already_spent_usd=already_spent_usd,
        backend=backend,
    )
    monitor = monitor_cpu_analysis_until_termination(
        app_id=str(launch["app_id"]),
        function_call_id=str(launch["function_call_id"]),
        projected_envelope_usd=float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD),
        already_spent_usd=float(
            already_spent_usd
            if already_spent_usd is not None
            else launch["preflight"]["t011_r2_already_spent_usd"]
        ),
        stop_fn=backend.stop_app,
        poll_call_fn=lambda call_id, timeout_seconds=None: backend.poll_call(
            call_id, timeout_seconds=timeout_seconds
        ),
        poll_sleep_seconds=0.0,
        max_polls=8,
        launched_at_unix=float(launch["launched_at_unix"]),
    )
    if not monitor["ok"]:
        raise PreflightError(
            f"CPU analysis monitor failed: {monitor.get('error') or monitor}"
        )
    remote = f"{ANALYSIS_CPU_OUTPUT_VOLUME_REMOTE}/{ANALYSIS_CPU_RUN_ID}"
    retrieved = retrieve_cpu_analysis_outputs(
        dest=retrieve_dest,
        remote=remote,
        retrieve_fn=backend.retrieve_outputs,
    )
    billing = reconcile_cpu_analysis_billing(
        app_id=str(launch["app_id"]),
        measured_usd=float(measured_usd),
        source=billing_source,
    )
    return {
        "ok": True,
        "task": TASK_ID,
        "launch": launch,
        "monitor": monitor,
        "retrieve": retrieved,
        "billing": billing,
        "paid_modal_execution": bool(getattr(backend, "contacted_modal", False)),
        "genuine_analysis_executed": not bool(
            (monitor.get("call_result") or {}).get("synthetic")
        ),
    }


def run_synthetic_cpu_analysis_path(
    *,
    tmp_root: Path,
    n_bootstrap: int = 16,
    stop_fn: StopFn | None = None,
) -> dict[str, Any]:
    """Exercise production orchestration with synthetic fixtures + mocked Modal.

    Does not contact Modal, does not load genuine Path-C activations, does not spend.
    Uses the same mock paired-session extractors as T011-R2 integration tests.
    """
    from routerinterp.representations.t011_r2.closeout import (
        verify_closeout_artifact_seals,
    )
    from routerinterp.representations.t011_r2.execute_modal import (
        picklable_mock_extract_factory,
        run_paired_sessions,
    )
    from routerinterp.representations.t011_r2.pilot_catalog import (
        load_pilot_extraction_rows,
    )
    from routerinterp.representations.t011_r2.pins import expected_runtime_identity

    tmp_root = Path(tmp_root)
    preflight = preflight_cpu_analysis()
    artifact_dir = tmp_root / "artifacts"
    staged = stage_cpu_analysis_artifacts(artifact_dir)

    # Remote-equivalent volume mirror under /models-style layout.
    volumes = path_c_volume_paths()
    volume_mirror = tmp_root / "models" / PATH_C_ACTIVATIONS_VOLUME_REMOTE
    paired = run_paired_sessions(
        records=load_pilot_extraction_rows(repo_root()),
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=volume_mirror,
        require_independent_processes=True,
        execution_sha=EXECUTION_SHA_T011_R2_B,
    )

    mock_app_id = "ap-SYNTH-CPU-ANALYSIS"
    mock_call_id = "fc-SYNTH-CPU-ANALYSIS"
    monitor = monitor_cpu_analysis_until_termination(
        app_id=mock_app_id,
        function_call_id=mock_call_id,
        projected_envelope_usd=float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD),
        already_spent_usd=float(preflight["t011_r2_already_spent_usd"]),
        stop_fn=stop_fn
        or (
            lambda app_id: {
                "app_id": app_id,
                "state": "STOPPED",
                "verified": True,
            }
        ),
        poll_call_fn=lambda _call_id, timeout_seconds=None: {
            "status": "completed",
            "app_id": mock_app_id,
            "timeout_seconds": timeout_seconds,
        },
        max_polls=2,
        poll_sleep_seconds=0.0,
    )

    sha = preflight["git_commit_sha"]
    auth = build_auth_payload(
        git_commit_sha=sha,
        run_id=ANALYSIS_CPU_RUN_ID,
        paid_execution_authorized=False,
        cpu_analysis=True,
    )
    output_mount = tmp_root / "models" / ANALYSIS_CPU_OUTPUT_VOLUME_REMOTE / (
        ANALYSIS_CPU_RUN_ID
    )
    body = run_remote_cpu_analysis_body(
        build_remote_analysis_payload(
            git_commit_sha=sha,
            auth=auth,
            allow_synthetic_fixture=True,
            n_bootstrap=int(n_bootstrap),
            allow_test_bootstrap=True,
            activations_mount_root=str(volume_mirror),
            artifact_mount_dir=str(output_mount),
            repo_root_remote=str(repo_root()),
        )
    )

    pe = (
        repo_root()
        / "execution_records"
        / EVIDENCE_DIRNAME
        / PAIRED_EXTRACTION_DIRNAME
    )
    for name in ("launch.json", "monitor.json", "retrieve.json"):
        shutil.copyfile(pe / name, artifact_dir / name)
    analyze_json = output_mount / "analyze.json"
    shutil.copyfile(analyze_json, artifact_dir / "analyze.json")
    stage_hashes = output_mount / "stage_hashes.json"
    if stage_hashes.is_file():
        shutil.copyfile(stage_hashes, artifact_dir / "stage_hashes.json")
    committed_closeout = verify_closeout_artifact_seals(
        artifact_dir, require_committed_extraction_seal=True
    )

    fallback_dir = tmp_root / "fallback_refuse"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    for stage in ("launch", "monitor", "retrieve"):
        write_stage_artifact(
            fallback_dir,
            stage,
            {"ok": True, "synthetic": True, "note": "not-530dab1"},
        )
    write_stage_artifact(
        fallback_dir,
        "analyze",
        json.loads(analyze_json.read_text(encoding="utf-8")),
    )
    fallback_refused = None
    try:
        verify_closeout_artifact_seals(
            fallback_dir, require_committed_extraction_seal=True
        )
        fallback_blocked = False
    except PreflightError as exc:
        fallback_blocked = True
        fallback_refused = str(exc)

    launch_refused = None
    try:
        launch_detached_cpu_analysis()
        launch_blocked = False
    except PreflightError as exc:
        launch_blocked = True
        launch_refused = str(exc)

    return {
        "ok": True,
        "task": TASK_ID,
        "preparation_budget_usd": 0.0,
        "paid_modal_execution": False,
        "genuine_analysis_executed": False,
        "preflight": {
            "ok": preflight["ok"],
            "projected_envelope_usd": preflight["projected_envelope_usd"],
            "cpu_analysis_authorized": preflight["cpu_analysis_authorized"],
            "stop_at_authorization_gate": preflight["stop_at_authorization_gate"],
            "packaging_ok": preflight["packaging"]["ok"],
            "historical_activations_packaged": preflight["packaging"][
                "historical_activations_packaged"
            ],
            "volume_inputs": preflight["packaging"]["volume_inputs"],
        },
        "staged_extraction": {
            "ok": staged["ok"],
            "require_committed_extraction_seal": True,
            "seal_matched": staged["extraction_seal"]["matched"],
        },
        "synthetic_activations": {
            "ok": paired["ok"],
            "independent_processes": paired.get("independent_processes"),
            "extractor": "picklable_mock_extract_factory",
            "remote_equivalent_root": str(volume_mirror),
            "path_c_volume_paths": volumes,
        },
        "mocked_monitor": {
            "ok": monitor["ok"],
            "verified_termination": monitor["verified_termination"],
            "completion_verified": monitor["completion_verified"],
            "app_id_matched": monitor["app_id_matched"],
            "app_id": mock_app_id,
            "function_call_id": mock_call_id,
        },
        "remote_body_local": {
            "ok": body["ok"],
            "synthetic": body["synthetic"],
            "n_bootstrap": body["n_bootstrap"],
            "stage_seal_sha256": body["stage_seal"]["sha256"],
            "has_execution_sha": bool(body.get("execution_sha")),
            "has_analysis_implementation_sha": bool(
                body.get("analysis_implementation_sha")
            ),
            "analysis_implementation_sha": body.get("analysis_implementation_sha"),
            "activations_root": body.get("activations_root"),
        },
        "committed_seal_gate": {
            "mode": committed_closeout["mode"],
            "ok": committed_closeout["ok"],
            "fallback_reseal_refused": fallback_blocked,
            "fallback_refusal": fallback_refused,
        },
        "authorization_gate": {
            "launch_blocked": launch_blocked,
            "refusal": launch_refused,
            "CPU_ANALYSIS_AUTHORIZED": CPU_ANALYSIS_AUTHORIZED,
        },
        "frozen_protocol": {
            "n_bootstrap": N_BOOTSTRAP,
            "n_iterations": N_ITERATIONS,
            "envelope_usd": ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
        },
        "stop": (
            "Remote execution integration implemented; synthetic path exercised; "
            "stop for research-lead verification before paid execution"
        ),
    }


def run_authorized_branch_isolated(
    *,
    tmp_root: Path,
) -> dict[str, Any]:
    """Authorized execution branch in isolated remote-equivalent FS ($0 mocked).

    Caller must patch ``CPU_ANALYSIS_AUTHORIZED`` to True and set
    ``CPU_ANALYSIS_EXECUTE_ENV=1`` in the relevant modules before calling.
    Does not contact Modal or spend.
    """
    from routerinterp.execution import approvals as approvals_mod
    from routerinterp.execution.approvals import Ledger
    from routerinterp.representations.t011_r2.execute_modal import (
        picklable_mock_extract_factory,
        run_paired_sessions,
    )
    from routerinterp.representations.t011_r2.pilot_catalog import (
        load_pilot_extraction_rows,
    )
    from routerinterp.representations.t011_r2.pins import expected_runtime_identity

    if not CPU_ANALYSIS_AUTHORIZED:
        raise PreflightError(
            "run_authorized_branch_isolated requires CPU_ANALYSIS_AUTHORIZED=True"
        )

    tmp_root = Path(tmp_root)
    models_root = tmp_root / "models"
    acts_root = models_root / PATH_C_ACTIVATIONS_VOLUME_REMOTE
    out_remote = f"{ANALYSIS_CPU_OUTPUT_VOLUME_REMOTE}/{ANALYSIS_CPU_RUN_ID}"
    out_mount = models_root / out_remote
    retrieve_dest = tmp_root / "retrieve_local"
    ledger_file = tmp_root / "ledger.json"
    Ledger(reserved={}, consumed={}, source_path=ledger_file).save()

    paired = run_paired_sessions(
        records=load_pilot_extraction_rows(repo_root()),
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=acts_root,
        require_independent_processes=True,
        execution_sha=EXECUTION_SHA_T011_R2_B,
    )

    mock_app_id = "ap-MOCK-CPU-AUTH"
    mock_call_id = "fc-MOCK-CPU-AUTH"
    sha, _tree = require_verified_git_sha(allow_dirty=True)

    class _FakeBackend:
        contacted_modal = False

        def __init__(self) -> None:
            self.payload: dict[str, Any] | None = None
            self.polls = 0

        def launch(
            self, payload: dict[str, Any], *, git_commit_sha: str
        ) -> dict[str, Any]:
            if git_commit_sha != payload.get("analysis_implementation_sha"):
                raise PreflightError("launcher SHA must bind remote provenance")
            # Keep launch record on remote mount paths; rewrite only for body.
            local_payload = dict(payload)
            local_payload["activations_root"] = str(acts_root)
            local_payload["artifact_dir"] = str(out_mount)
            local_payload["repo_root"] = str(repo_root())
            local_payload["allow_synthetic_fixture"] = True
            local_payload["allow_test_bootstrap"] = True
            local_payload["n_bootstrap"] = 16
            self.payload = local_payload
            return {
                "ok": True,
                "detached": True,
                "app_id": mock_app_id,
                "function_call_id": mock_call_id,
                "launched_at_unix": time.time(),
            }

        def poll_call(
            self, function_call_id: str, *, timeout_seconds: float | None = None
        ) -> dict[str, Any]:
            del timeout_seconds
            self.polls += 1
            if function_call_id != mock_call_id:
                raise PreflightError("unexpected function_call_id")
            if self.payload is None:
                raise PreflightError("poll before launch")
            body = run_remote_cpu_analysis_body(self.payload)
            return {
                "status": "completed",
                "app_id": mock_app_id,
                "function_call_id": function_call_id,
                "result": body,
                "synthetic": True,
            }

        def stop_app(self, app_id: str) -> dict[str, Any]:
            return {"app_id": app_id, "state": "STOPPED", "verified": True}

        def retrieve_outputs(self, remote: str, dest: Path) -> dict[str, Any]:
            if remote != out_remote:
                raise PreflightError(f"unexpected retrieve remote {remote}")
            dest = Path(dest)
            dest.mkdir(parents=True, exist_ok=True)
            if out_mount.is_dir():
                for path in out_mount.iterdir():
                    if path.is_file():
                        shutil.copyfile(path, dest / path.name)
            return {"ok": True, "remote": remote, "dest": str(dest), "copied": True}

    original_ledger_path = approvals_mod.ledger_path
    original_preflight = preflight_cpu_analysis

    def _clean_preflight(**kwargs: Any) -> dict[str, Any]:
        kwargs = dict(kwargs)
        kwargs["require_clean_tree"] = False
        report = original_preflight(**kwargs)
        report["working_tree"] = "clean"
        return report

    approvals_mod.ledger_path = lambda: ledger_file  # type: ignore[assignment]
    backend = _FakeBackend()
    try:
        # Allow dirty trees in isolated tests while still binding launcher SHA.
        globals_preflight = globals()
        globals_preflight["preflight_cpu_analysis"] = _clean_preflight
        # launch_detached closes over module-level preflight_cpu_analysis via
        # name lookup — patch the module attribute used by the workflow.
        import routerinterp.representations.t011_r2.execute_cpu_analysis as self_mod

        self_mod.preflight_cpu_analysis = _clean_preflight  # type: ignore[assignment]
        workflow = run_authorized_cpu_analysis_workflow(
            backend=backend,
            retrieve_dest=retrieve_dest,
            measured_usd=0.0,
            already_spent_usd=0.0,
            billing_source="synthetic_zero_dollar_mock",
        )
    finally:
        approvals_mod.ledger_path = original_ledger_path  # type: ignore[assignment]
        import routerinterp.representations.t011_r2.execute_cpu_analysis as self_mod

        self_mod.preflight_cpu_analysis = original_preflight  # type: ignore[assignment]

    return {
        "ok": True,
        "task": TASK_ID,
        "baseline": BASELINE,
        "paid_modal_execution": False,
        "genuine_analysis_executed": False,
        "isolated_remote_equivalent": True,
        "paired_synthetic": {
            "ok": paired["ok"],
            "activations_root": str(acts_root),
        },
        "workflow": {
            "ok": workflow["ok"],
            "app_id": workflow["launch"]["app_id"],
            "function_call_id": workflow["launch"]["function_call_id"],
            "reservation_usd": workflow["launch"]["reservation"]["reserved_usd"],
            "monitor_ok": workflow["monitor"]["ok"],
            "completion_verified": workflow["monitor"]["completion_verified"],
            "app_id_matched": workflow["monitor"]["app_id_matched"],
            "verified_termination": workflow["monitor"]["verified_termination"],
            "retrieve_remote": workflow["retrieve"]["remote"],
            "billing_measured_usd": workflow["billing"]["billing"]["measured_usd"],
            "payload_volume_paths": workflow["launch"]["payload_volume_paths"],
            "analysis_implementation_sha": sha,
            "polls": backend.polls,
        },
        "ledger_path": str(ledger_file),
        "retrieve_dest": str(retrieve_dest),
    }


def build_authorization_gate_report(tmp_root: Path) -> dict[str, Any]:
    """Archive deliverable for T011-R2-D-R2 ($0)."""
    path = run_synthetic_cpu_analysis_path(tmp_root=tmp_root)
    preflight = preflight_cpu_analysis()
    return {
        "ok": True,
        "task": TASK_ID,
        "baseline": BASELINE,
        "owner_budget_amendment": {
            "t011_family_ceiling_usd": PROJECT_CUMULATIVE_CEILING_USD,
            "cpu_analysis_envelope_usd": ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
            "lifetime_planning_target_usd": LIFETIME_PROJECT_PLANNING_TARGET_USD,
            "lifetime_is_auto_termination": False,
            "all_intensive_workloads_on_modal": True,
        },
        "preflight": preflight,
        "synthetic_path": path,
        "blockers_resolved": [
            "historical_activations_and_dependencies_packaged",
            "remote_provenance_bound_to_launcher_verified_sha",
            "cpu_worker_authorization_propagation_fixed",
            "detached_launch_poll_watchdog_terminate_retrieve_billing_workflow",
        ],
        "paid_modal_execution": False,
        "genuine_analysis_executed": False,
        "scientific_interpretation": False,
        "t012": False,
        "stop_for_research_lead_verification": True,
    }
