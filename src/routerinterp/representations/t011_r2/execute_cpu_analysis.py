"""Executable Modal CPU analysis path for T011-R2-D-R1.

Reuses T011-R1 Modal CPU patterns (image packaging, detached launch seam,
watchdog + verified termination) for analyzing preserved Path-C activations.

Paid/genuine Modal launch remains fail-closed until ``CPU_ANALYSIS_AUTHORIZED``
and research-lead verification. Local smoke exercises the production path with
synthetic fixtures and mocked external Modal calls only ($0).
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
from routerinterp.representations.t011_r2.lifecycle import analyze_retrieved_activations
from routerinterp.representations.t011_r2.safeguards import ExpenditureWatchdog
from routerinterp.representations.t011_r2.spec import (
    ANALYSIS_CPU_APP_NAME,
    ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
    ANALYSIS_CPU_RUN_ID,
    ANALYSIS_CPU_VOLUME_REMOTE,
    ANALYSIS_CPU_WATCHDOG_SECONDS,
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    EVIDENCE_DIRNAME,
    EXECUTION_SHA_T011_R2_B,
    GPU_EXECUTION_AUTHORIZED,
    LIFETIME_PROJECT_PLANNING_TARGET_USD,
    MODELS_VOLUME_NAME,
    N_BOOTSTRAP,
    N_ITERATIONS,
    PAIRED_EXTRACTION_DIRNAME,
    PAIRED_EXTRACTION_SEAL_COMMIT,
    PARENT_EVIDENCE_DIRNAME,
    PILOT_PLANNING_CEILING_USD,
    PROJECT_CUMULATIVE_CEILING_USD,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import (
    VOLUME_MOUNT,
    stop_and_verify_app,
)

StopFn = Callable[[str], dict[str, Any]]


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
    """Declare files that must be present for remote CPU analysis."""
    root = Path(root or repo_root())
    pe = root / "execution_records" / EVIDENCE_DIRNAME / PAIRED_EXTRACTION_DIRNAME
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
    return {
        "ok": not missing,
        "missing": missing,
        "files": present,
        "volume_inputs": {
            "models_volume": MODELS_VOLUME_NAME,
            "activation_remote_prefix": (
                f"{ANALYSIS_CPU_VOLUME_REMOTE}/activations "
                "(or launch-scoped Path-C trees on routerinterp-models)"
            ),
            "analysis_output_remote": f"{ANALYSIS_CPU_VOLUME_REMOTE}/outputs",
        },
        "image_dependencies": [
            "src/",
            "configs/",
            "pyproject.toml",
            "execution_records/t011_r1/directions.json",
            "execution_records/t011_r2/paired_extraction/"
            "{launch,monitor,retrieve,artifact_hashes,billing_post_run}.json",
            "execution_records/t011_r2/sample_pilot.json",
            "tests/fixtures/t011_r2_pilot_discovery_rows.json",
        ],
        "paired_extraction_seal_commit": PAIRED_EXTRACTION_SEAL_COMMIT,
        "extraction_execution_sha": EXECUTION_SHA_T011_R2_B,
    }


def preflight_cpu_analysis(
    *,
    already_spent_t011_r2_usd: float | None = None,
    already_spent_t011_family_usd: float | None = None,
) -> dict[str, Any]:
    """Envelope and dual-ceiling checks; does not authorize spend."""
    from routerinterp.representations.t011_r2.expenditure import (
        expenditure_separation_report,
        load_archived_billing_unique,
    )

    envelope = projected_analysis_cpu_envelope()
    projected = float(envelope["projected_usd"]["conservative_envelope_usd"])
    if abs(projected - float(ANALYSIS_CPU_PROJECTED_ENVELOPE_USD)) > 1e-9:
        # Envelope must remain the frozen $2.50 owner-approved figure.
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
    sha, tree = require_verified_git_sha(allow_dirty=True)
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


def run_remote_cpu_analysis_body(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Modal worker body: integrity → analyze → seal → persist metadata.

    Production requires authorization. Synthetic/mock payloads are refused unless
    ``allow_synthetic_fixture`` is explicitly set (local smoke only).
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
    )
    seal = write_stage_artifact(artifact_dir, "analyze", analyze)
    integrity_path = artifact_dir / "activation_integrity.json"
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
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
        "volume_remote_prefix": ANALYSIS_CPU_VOLUME_REMOTE,
        "allow_synthetic_fixture": allow_synthetic,
    }


def monitor_cpu_analysis_until_termination(
    *,
    app_id: str,
    projected_envelope_usd: float,
    already_spent_usd: float = 0.0,
    stop_fn: StopFn | None = None,
    poll_fn: Callable[[], dict[str, Any]] | None = None,
    max_polls: int = 3,
    poll_sleep_seconds: float = 0.0,
) -> dict[str, Any]:
    """Watchdog + verified termination (mirrors T011-R2 / T011-R1 patterns)."""
    from routerinterp.representations.t011_r2.safeguards import CancelToken

    stop = stop_fn or stop_and_verify_app
    cancel = CancelToken()
    expenditure = ExpenditureWatchdog(
        projected_envelope_usd=float(projected_envelope_usd),
        already_spent_usd=float(already_spent_usd),
        ceiling_usd=float(PILOT_PLANNING_CEILING_USD),
        cancel_token=cancel,
        on_trip=lambda _reason: stop(app_id),
    )
    agg = AggregateWatchdog(
        limit_seconds=float(ANALYSIS_CPU_WATCHDOG_SECONDS),
        stop_fn=lambda: stop(app_id),
    )
    agg.start()
    expenditure.record(0.0, stage="cpu_analysis.monitor_start")
    status = {"status": "running", "app_id": app_id}
    for i in range(max_polls):
        agg.mark_stage(f"cpu_analysis.poll.{i}")
        agg.check(stage=f"cpu_analysis.poll.{i}")
        if poll_fn is not None:
            status = poll_fn()
        if status.get("status") in {"completed", "stopped", "failed"}:
            break
        if poll_sleep_seconds > 0:
            time.sleep(poll_sleep_seconds)
    expenditure.record(
        float(projected_envelope_usd), stage="cpu_analysis.sessions_terminated"
    )
    stop_evidence = stop(app_id)
    verified = bool(
        stop_evidence.get("verified")
        or str(stop_evidence.get("state") or "").upper() == "STOPPED"
    )
    status_ok = status.get("status") in {"completed", "stopped", None}
    return {
        "ok": bool(verified and status_ok),
        "app_id": app_id,
        "status": status.get("status"),
        "verified_termination": verified,
        "stop_evidence": stop_evidence,
        "watchdog_stages": list(agg.stages),
        "expenditure_watchdog_events": list(expenditure.events),
        "aggregate_watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
    }


def launch_detached_cpu_analysis(
    *,
    activations_root: Path,
    artifact_dir: Path,
    already_spent_usd: float = 0.0,
) -> dict[str, Any]:
    """Paid detached Modal launch — refused until CPU analysis is authorized."""
    require_cpu_analysis_authorization()
    preflight = preflight_cpu_analysis(already_spent_t011_r2_usd=already_spent_usd)
    if preflight["working_tree"] == "dirty":
        raise PreflightError("CPU analysis launch refuses dirty working tree")
    sha = preflight["git_commit_sha"]
    staged = stage_cpu_analysis_artifacts(artifact_dir)
    auth = build_auth_payload(
        git_commit_sha=sha,
        run_id=ANALYSIS_CPU_RUN_ID,
        paid_execution_authorized=True,
        cpu_analysis=True,
    )
    from modal_jobs.t011_r2_cpu_analysis import build_app

    app = build_app()
    payload = {
        **auth,
        "repo_root": "/root",
        "activations_root": str(activations_root),
        "artifact_dir": str(artifact_dir),
        "expected_execution_sha": EXECUTION_SHA_T011_R2_B,
        "n_bootstrap": N_BOOTSTRAP,
        "allow_synthetic_fixture": False,
    }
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
        "preflight": preflight,
        "staged_extraction": staged,
        "payload_keys": sorted(payload),
        "volume": MODELS_VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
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

    volume_mirror = tmp_root / "activations"
    paired = run_paired_sessions(
        records=load_pilot_extraction_rows(repo_root()),
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=volume_mirror,
        require_independent_processes=True,
        execution_sha=EXECUTION_SHA_T011_R2_B,
    )

    mock_app_id = "ap-SYNTH-CPU-ANALYSIS"
    monitor = monitor_cpu_analysis_until_termination(
        app_id=mock_app_id,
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
        poll_fn=lambda: {"status": "completed", "app_id": mock_app_id},
        max_polls=2,
    )

    sha = preflight["git_commit_sha"]
    auth = build_auth_payload(
        git_commit_sha=sha,
        run_id=ANALYSIS_CPU_RUN_ID,
        paid_execution_authorized=False,
        cpu_analysis=True,
    )
    body = run_remote_cpu_analysis_body(
        {
            **auth,
            "repo_root": str(repo_root()),
            "activations_root": str(volume_mirror),
            "artifact_dir": str(artifact_dir),
            "expected_execution_sha": EXECUTION_SHA_T011_R2_B,
            "n_bootstrap": int(n_bootstrap),
            "allow_synthetic_fixture": True,
            "allow_test_bootstrap": True,
        }
    )

    # Production closeout for CPU analysis: keep archived L/M/R byte-identical to
    # 530dab1 and require committed-seal mode (no runtime reseal fallback).
    pe = (
        repo_root()
        / "execution_records"
        / EVIDENCE_DIRNAME
        / PAIRED_EXTRACTION_DIRNAME
    )
    for name in ("launch.json", "monitor.json", "retrieve.json"):
        shutil.copyfile(pe / name, artifact_dir / name)
    committed_closeout = verify_closeout_artifact_seals(
        artifact_dir, require_committed_extraction_seal=True
    )

    # Negative: resealed non-historical L/M/R must be refused under this mode.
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
        json.loads((artifact_dir / "analyze.json").read_text(encoding="utf-8")),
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
        launch_detached_cpu_analysis(
            activations_root=volume_mirror,
            artifact_dir=artifact_dir / "paid_launch_attempt",
        )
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
        },
        "mocked_monitor": {
            "ok": monitor["ok"],
            "verified_termination": monitor["verified_termination"],
            "app_id": mock_app_id,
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
            "Executable Modal CPU analysis path implemented; synthetic path "
            "exercised; stop for research-lead verification before paid execution"
        ),
    }


def build_authorization_gate_report(tmp_root: Path) -> dict[str, Any]:
    """Archive deliverable for T011-R2-D-R1 ($0)."""
    path = run_synthetic_cpu_analysis_path(tmp_root=tmp_root)
    preflight = preflight_cpu_analysis()
    return {
        "ok": True,
        "task": TASK_ID,
        "baseline": "b5df7773033bd6a8af89c59f9491a62bfc9a1b37",
        "owner_budget_amendment": {
            "t011_family_ceiling_usd": PROJECT_CUMULATIVE_CEILING_USD,
            "cpu_analysis_envelope_usd": ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
            "lifetime_planning_target_usd": LIFETIME_PROJECT_PLANNING_TARGET_USD,
            "lifetime_is_auto_termination": False,
            "all_intensive_workloads_on_modal": True,
        },
        "preflight": preflight,
        "synthetic_path": path,
        "paid_modal_execution": False,
        "genuine_analysis_executed": False,
        "scientific_interpretation": False,
        "t012": False,
        "stop_for_research_lead_verification": True,
    }
