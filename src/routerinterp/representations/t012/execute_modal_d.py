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
from routerinterp.representations.t012.integrity_d import correction_dir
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
    if n_resamples < N_NULL_RESAMPLES_MIN:
        raise PreflightError(
            f"n_null_resamples={n_resamples} below min {N_NULL_RESAMPLES_MIN}"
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
    return {
        **auth,
        "task_id": TASK_ID,
        "routing_dir": f"/models/{routing}",
        "activations_dir": f"/models/{activations}",
        "output_dir": f"/models/{output}",
        "n_null_resamples": n_resamples,
        "texts": texts,
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "exploratory": True,
        "statistical_amendment_id": "T012-D-STAT-01",
        "require_green_ci_at_launch_sha": True,
    }


def build_calibration_payload(*, git_commit_sha: str) -> dict[str, Any]:
    auth = build_auth_payload(
        git_commit_sha=git_commit_sha,
        run_id=CALIBRATION_RUN_ID,
        calibration=True,
    )
    return {
        **auth,
        "task_id": TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "projected_envelope_usd": PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
        "suite": "modal_full",
    }


def launch_cpu_analysis_live(
    *,
    root: Path | None = None,
    backend: ModalBackend | None = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    root = root or repo_root()
    if not cpu_analysis_permitted():
        raise PreflightError(
            "T012-D CPU analysis refused: authorize flags + env required"
        )
    sha, tree = require_verified_git_sha(allow_dirty=allow_dirty)
    if tree != "clean" and not allow_dirty:
        raise PreflightError("live launch requires clean working tree")
    payload = build_cpu_analysis_payload(git_commit_sha=sha, root=root)
    out = analysis_evidence_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    if backend is not None:
        launch = backend.launch_cpu(payload)
    else:
        from modal_jobs import t012_d_cpu_analysis as cpu_runtime

        launch = cpu_runtime.launch_detached_cpu_analysis(payload)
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
    }
    persist_launch_state(out / "launch_state.json", state)
    (out / "launch.json").write_text(
        json.dumps({"launch": launch, "state": state}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return {"ok": True, "state": state, "launch": launch}


def launch_calibration_live(
    *,
    root: Path | None = None,
    backend: ModalBackend | None = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    root = root or repo_root()
    if not calibration_permitted():
        raise PreflightError(
            "T012-D calibration refused: authorize flags + env required"
        )
    sha, tree = require_verified_git_sha(allow_dirty=allow_dirty)
    if tree != "clean" and not allow_dirty:
        raise PreflightError("live launch requires clean working tree")
    payload = build_calibration_payload(git_commit_sha=sha)
    out = calibration_evidence_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    if backend is not None:
        launch = backend.launch_cpu({**payload, "calibration": True})
    else:
        raise PreflightError(
            "live calibration launch requires Modal runtime wiring under auth"
        )
    state = {
        "task": TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "app_name": CALIBRATION_CPU_APP_NAME,
        "app_id": launch["app_id"],
        "function_call_id": launch["function_call_id"],
        "git_commit_sha": sha,
        "projected_envelope_usd": PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
        "launched_at_unix": time.time(),
        "detached": True,
        "watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
        "calibration": True,
        "recovery_without_relaunch": True,
    }
    persist_launch_state(out / "launch_state.json", state)
    return {"ok": True, "state": state, "launch": launch}


def recover_monitor_from_launch_state(
    *,
    launch_state_path: Path,
    already_spent_usd: float = 0.0,
    backend: ModalBackend | None = None,
) -> dict[str, Any]:
    """Resume monitor without relaunch (F6 lifecycle)."""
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
