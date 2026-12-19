"""T012-D Modal CPU launcher: detach, launch state, monitor, seal, billing."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t012.authorization_d import (
    build_auth_payload,
    calibration_permitted,
    cpu_analysis_permitted,
)
from routerinterp.representations.t012.execute_modal import (
    ModalBackend,
    load_launch_state,
    monitor_until_termination,
    persist_launch_state,
)
from routerinterp.representations.t012.integrity_d import (
    build_routing_activation_manifest,
    correction_dir,
)
from routerinterp.representations.t012.readiness_d import (
    load_calibration_acceptance,
    release_t012_d_reservation,
    reserve_t012_d_launch,
    verify_green_ci_at_sha,
)
from routerinterp.representations.t012.spec_d import (
    ANALYSIS_CPU_APP_NAME,
    ANALYSIS_CPU_WATCHDOG_SECONDS,
    CALIBRATION_CPU_APP_NAME,
    CALIBRATION_RUN_ID,
    N_NULL_RESAMPLES_MIN,
    N_NULL_RESAMPLES_TARGET,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
    REUSE_ROUTING_VOLUME_REMOTE,
    ROUTING_ANALYSIS_RUN_ID,
    TASK_ID,
)


def analysis_evidence_dir(root: Path | None = None) -> Path:
    return correction_dir(root) / "modal_cpu_analysis"


def calibration_evidence_dir(root: Path | None = None) -> Path:
    return correction_dir(root) / "modal_cpu_calibration"


def build_cpu_analysis_payload(
    *,
    git_commit_sha: str,
    routing_remote: str | None = None,
    activations_remote: str | None = None,
    output_remote: str | None = None,
    n_null_resamples: int | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    root = root or repo_root()
    n_resamples = int(n_null_resamples or N_NULL_RESAMPLES_TARGET)
    if n_resamples < N_NULL_RESAMPLES_TARGET:
        raise PreflightError(
            f"n_null_resamples={n_resamples} below production target "
            f"{N_NULL_RESAMPLES_TARGET}"
        )
    routing = routing_remote or REUSE_ROUTING_VOLUME_REMOTE
    activations = activations_remote or routing
    output = output_remote or f"t012/{ROUTING_ANALYSIS_RUN_ID}"
    auth = build_auth_payload(
        git_commit_sha=git_commit_sha,
        run_id=ROUTING_ANALYSIS_RUN_ID,
        calibration=False,
    )
    rows = load_pilot_extraction_rows(root)
    texts = {str(r["record_id"]): str(r.get("raw_text") or "") for r in rows}
    acceptance = load_calibration_acceptance(root)
    if acceptance is None or not acceptance.get("accepted"):
        raise PreflightError(
            "calibration acceptance artifact required before analysis payload"
        )
    manifest = build_routing_activation_manifest(root)
    if not manifest.get("ok"):
        raise PreflightError("committed routing/activation manifest not ok")
    return {
        **auth,
        "task_id": TASK_ID,
        "routing_dir": f"/models/{routing}",
        "activations_dir": f"/models/{activations}",
        "output_dir": f"/models/{output}",
        "n_null_resamples": n_resamples,
        "n_null_resamples_min": N_NULL_RESAMPLES_MIN,
        "n_null_resamples_target": N_NULL_RESAMPLES_TARGET,
        "texts": texts,
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "exploratory": True,
        "statistical_amendment_id": "T012-D-STAT-01",
        "require_green_ci_at_launch_sha": True,
        "calibration_acceptance": acceptance,
        "committed_manifest": {
            "n_records": manifest["n_records"],
            "record_ids": manifest["record_ids"],
            "records": manifest["records"],
            "source": manifest["source"],
        },
        "enforce_input_integrity": True,
    }


def build_calibration_payload(
    *,
    git_commit_sha: str,
    root: Path | None = None,
) -> dict[str, Any]:
    root = root or repo_root()
    auth = build_auth_payload(
        git_commit_sha=git_commit_sha,
        run_id=CALIBRATION_RUN_ID,
        calibration=True,
    )
    manifest = build_routing_activation_manifest(root)
    if not manifest.get("ok"):
        raise PreflightError(
            "committed routing/activation manifest required for calibration"
        )
    return {
        **auth,
        "task_id": TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "output_dir": f"/models/t012/{CALIBRATION_RUN_ID}",
        "projected_envelope_usd": PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
        "suite": "modal_full",
        "require_green_ci_at_launch_sha": True,
        "n_null_resamples": N_NULL_RESAMPLES_MIN,
        "no_automatic_retries": True,
        "hypothesis_family_unchanged": True,
        "committed_manifest": {
            "ok": True,
            "n_records": manifest["n_records"],
            "record_ids": manifest["record_ids"],
            "records": manifest["records"],
            "source": manifest.get("source"),
            "routing_volume_remote": manifest.get("routing_volume_remote")
            or REUSE_ROUTING_VOLUME_REMOTE,
            "loaded_from_committed_prep_manifest": bool(
                manifest.get("loaded_from_committed_prep_manifest")
            ),
        },
    }


def launch_cpu_analysis_live(
    *,
    root: Path | None = None,
    backend: ModalBackend | None = None,
    allow_dirty: bool = False,
    allow_mock_ci: bool = False,
    mock_ci: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = root or repo_root()
    if not cpu_analysis_permitted(root=root):
        raise PreflightError(
            "T012-D CPU analysis refused: authorize flags/env + "
            "calibration acceptance required"
        )
    sha, tree = require_verified_git_sha(allow_dirty=allow_dirty)
    if tree != "clean" and not allow_dirty:
        raise PreflightError("live launch requires clean working tree")
    ci = verify_green_ci_at_sha(sha, allow_mock=allow_mock_ci, mock_result=mock_ci)
    reservation = reserve_t012_d_launch(
        run_id=ROUTING_ANALYSIS_RUN_ID,
        amount_usd=PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    )
    try:
        payload = build_cpu_analysis_payload(git_commit_sha=sha, root=root)
        out = analysis_evidence_dir(root)
        out.mkdir(parents=True, exist_ok=True)
        if backend is not None:
            launch = backend.launch_cpu(payload)
        else:
            from modal_jobs import t012_d_cpu_analysis as cpu_runtime

            launch = cpu_runtime.launch_detached_cpu_analysis(payload)
    except BaseException:
        release_t012_d_reservation(run_id=ROUTING_ANALYSIS_RUN_ID)
        raise
    state = {
        "task": TASK_ID,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "app_name": ANALYSIS_CPU_APP_NAME,
        "app_id": launch["app_id"],
        "function_call_id": launch["function_call_id"],
        "git_commit_sha": sha,
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "artifact_volume_remote": f"t012/{ROUTING_ANALYSIS_RUN_ID}",
        "routing_volume_remote": REUSE_ROUTING_VOLUME_REMOTE,
        "launched_at_unix": time.time(),
        "detached": True,
        "watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
        "exploratory": True,
        "recovery_without_relaunch": True,
        "ci": ci,
        "reservation": reservation,
        "n_null_resamples": payload["n_null_resamples"],
    }
    persist_launch_state(out / "launch_state.json", state)
    (out / "launch.json").write_text(
        json.dumps({"launch": launch, "state": state}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return {"ok": True, "state": state, "launch": launch, "ci": ci}


def launch_calibration_live(
    *,
    root: Path | None = None,
    backend: ModalBackend | None = None,
    allow_dirty: bool = False,
    allow_mock_ci: bool = False,
    mock_ci: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = root or repo_root()
    if not calibration_permitted():
        raise PreflightError(
            "T012-D calibration refused: authorize flags + env required"
        )
    sha, tree = require_verified_git_sha(allow_dirty=allow_dirty)
    if tree != "clean" and not allow_dirty:
        raise PreflightError("live launch requires clean working tree")
    ci = verify_green_ci_at_sha(sha, allow_mock=allow_mock_ci, mock_result=mock_ci)
    reservation = reserve_t012_d_launch(
        run_id=CALIBRATION_RUN_ID,
        amount_usd=PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
    )
    try:
        payload = build_calibration_payload(git_commit_sha=sha, root=root)
        out = calibration_evidence_dir(root)
        out.mkdir(parents=True, exist_ok=True)
        if backend is not None:
            launch = backend.launch_cpu({**payload, "calibration": True})
        else:
            from modal_jobs import t012_d_cpu_analysis as cpu_runtime

            launch = cpu_runtime.launch_detached_calibration(payload)
    except BaseException:
        release_t012_d_reservation(run_id=CALIBRATION_RUN_ID)
        raise
    state = {
        "task": TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "app_name": CALIBRATION_CPU_APP_NAME,
        "app_id": launch["app_id"],
        "function_call_id": launch["function_call_id"],
        "git_commit_sha": sha,
        "projected_envelope_usd": PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
        "artifact_volume_remote": f"t012/{CALIBRATION_RUN_ID}",
        "launched_at_unix": time.time(),
        "detached": True,
        "watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
        "calibration": True,
        "recovery_without_relaunch": True,
        "ci": ci,
        "reservation": reservation,
    }
    persist_launch_state(out / "launch_state.json", state)
    (out / "launch.json").write_text(
        json.dumps({"launch": launch, "state": state}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return {"ok": True, "state": state, "launch": launch, "ci": ci}


def recover_monitor_from_launch_state(
    *,
    launch_state_path: Path,
    already_spent_usd: float = 0.0,
    backend: ModalBackend | None = None,
) -> dict[str, Any]:
    """Resume monitor without relaunch."""
    state = load_launch_state(launch_state_path)
    return monitor_until_termination(
        app_id=str(state["app_id"]),
        function_call_id=str(state["function_call_id"]),
        projected_envelope_usd=float(state["projected_envelope_usd"]),
        already_spent_usd=float(already_spent_usd),
        watchdog_seconds=float(
            state.get("watchdog_seconds") or ANALYSIS_CPU_WATCHDOG_SECONDS
        ),
        backend=backend,
    )


def retrieve_and_seal(
    *,
    backend: ModalBackend,
    remote: str,
    retrieved_dir: Path,
    git_commit_sha: str,
    billing: dict[str, Any] | None,
    calibration: bool = False,
) -> dict[str, Any]:
    retrieved = backend.retrieve(remote, retrieved_dir)
    if calibration:
        cal = retrieved_dir / "calibration.json"
        if not cal.is_file():
            raise PreflightError("missing calibration.json after retrieve")
        return {
            "ok": True,
            "retrieve": retrieved,
            "calibration_path": str(cal),
            "git_commit_sha": git_commit_sha,
            "billing": billing,
        }
    return {
        "ok": True,
        "retrieve": retrieved,
        "seal": seal_analysis_artifacts(
            retrieved_dir=retrieved_dir,
            git_commit_sha=git_commit_sha,
            billing=billing,
        ),
    }


def seal_analysis_artifacts(
    *,
    retrieved_dir: Path,
    git_commit_sha: str,
    billing: dict[str, Any] | None,
) -> dict[str, Any]:
    import hashlib

    analyze = retrieved_dir / "analyze.json"
    if not analyze.is_file():
        raise PreflightError(f"missing analyze.json under {retrieved_dir}")
    digest = hashlib.sha256(analyze.read_bytes()).hexdigest()
    seal = {
        "ok": True,
        "task": TASK_ID,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "git_commit_sha": git_commit_sha,
        "analyze_sha256": digest,
        "billing": billing,
        "sealed_at_unix": time.time(),
        "exploratory": True,
        "post_hoc_refetch": False,
    }
    (retrieved_dir / "artifact_seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return seal
