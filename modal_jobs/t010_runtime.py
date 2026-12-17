"""T010 pretrained extraction: T008 detached Modal lifecycle.

T010-B reuses the R8 pretrained extraction pipeline for the full discovery run.
Lifecycle registration, monitor acknowledgment, and verified termination
are required before a paid job is declared successful.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import load_approvals, lookup_approval
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    function_kwargs_from_spec,
)
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.modal_cancel import (
    is_modal_app_id,
    stop_and_verify_by_app_id,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.s0_lifecycle import (
    aggregate_watchdog_seconds,
    assert_checkpoint_acquired,
)
from routerinterp.fidelity.calibration_runtime import (
    attach_current_source_to_existing_image,
)
from routerinterp.fidelity.numerical_policy import POLICY_ID
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.representations.authorization import (
    require_pretrained_extraction_authorization,
)
from routerinterp.representations.cpu_integration import (
    run_cpu_integration_body,
    volume_cpu_output_subdir,
)
from routerinterp.representations.job import (
    VOLUME_MOUNT,
    full_resource_spec,
    run_pretrained_extraction_body,
    spec_for_run,
)
from routerinterp.representations.readiness import (
    stage_verified_lexicon,
    volume_output_subdir_for_attempt,
)
from routerinterp.representations.remote_fs import (
    REMOTE_ROOT,
    assert_remote_image_layout,
    attach_extraction_runtime_files,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    FULL_AGGREGATE_WATCHDOG_SECONDS,
    FULL_EXTRACTION_RUN_IDS,
    FULL_RUN_DISABLED,
    PINNED_IMAGE_ID,
    R1_RECOVERY_RUN_ID,
    R7_CPU_RUN_ID,
    SMOKE_AGGREGATE_WATCHDOG_SECONDS,
    SMOKE_RUN_IDS,
    T010_B_R1_PAID_EXECUTION_AUTHORIZED,
    T010_R7_CPU_INTEGRATION_AUTHORIZED,
    TASK_ID,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

GPU_APP_NAME = "routerinterp-pytorch-l40s-t010-extraction"
CPU_APP_NAME = "routerinterp-cpu-t010-r7-integration"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
GPU_SPEC = full_resource_spec()
GPU_KWARGS = function_kwargs_from_spec(GPU_SPEC)
CPU_SPEC = ResourceSpec(
    cpu_cores=4.0,
    memory_gib=16.0,
    gpu=None,
    max_runtime_seconds=600.0,
    startup_overhead_seconds=60.0,
    scaledown_window_seconds=10.0,
    startup_timeout_seconds=180.0,
    storage_gib_months=0.0,
    network_egress_gib=0.5,
    max_containers=1,
    min_containers=0,
    retries=0,
)
CPU_KWARGS = function_kwargs_from_spec(CPU_SPEC)
_cpu_runtime: dict[str, Any] | None = None

_gpu_runtime: dict[str, Any] | None = None
_detached_app_id: str | None = None
_app_run_cm: Any | None = None
_app_run_active = False


def reset_t010_runtime() -> None:
    close_detached_app_context()
    global _gpu_runtime, _cpu_runtime, _detached_app_id
    _gpu_runtime = None
    _cpu_runtime = None
    _detached_app_id = None


def app_run_context_is_active() -> bool:
    return bool(_app_run_active)


def require_running_app_context() -> None:
    """Refuse Function.spawn unless the detached app.run context is still open."""
    if not app_run_context_is_active():
        raise PreflightError(
            "Function.spawn is refused outside the running application context"
        )


def open_detached_app_context(app: Any) -> str:
    """Enter ``app.run(detach=True)`` and keep that context active."""
    global _app_run_cm, _app_run_active, _detached_app_id
    if app_run_context_is_active():
        raise PreflightError("detached app.run context is already active")
    cm = app.run(detach=True)
    cm.__enter__()
    _app_run_cm = cm
    _app_run_active = True
    app_id = str(getattr(app, "app_id", "") or "")
    if not is_modal_app_id(app_id):
        close_detached_app_context()
        raise RuntimeError(f"missing Modal app_id after detach: {app_id!r}")
    _detached_app_id = app_id
    return app_id


def close_detached_app_context() -> None:
    """Exit the held ``app.run(detach=True)`` context without stopping the app."""
    global _app_run_cm, _app_run_active
    cm = _app_run_cm
    _app_run_cm = None
    _app_run_active = False
    if cm is not None:
        cm.__exit__(None, None, None)


def require_active_auth(run_id: str) -> None:
    if AUTHORIZED_EXPENDITURE_USD <= 0.0:
        raise PreflightError(
            "T010-A authorized expenditure is $0; pretrained extraction "
            "and GPU jobs are refused"
        )
    matches = [
        row
        for row in load_approvals()
        if row.task_id == TASK_ID and row.run_id == run_id
    ]
    if len(matches) != 1:
        raise PreflightError(f"expected one approval for {TASK_ID}/{run_id}")
    from routerinterp.execution.approvals import is_activatable

    if not is_activatable(matches[0]):
        raise PreflightError(f"approval not activatable: {TASK_ID}/{run_id}")
    lookup_approval(TASK_ID, run_id)


def _build_image() -> Any:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    image = modal.Image.from_id(PINNED_IMAGE_ID)
    image = attach_current_source_to_existing_image(image)
    image = image.add_local_python_source("modal_jobs", copy=True)
    image = attach_extraction_runtime_files(image, root=repo_root())
    return image


def t010_extraction_orchestrator(payload: dict[str, Any]) -> dict[str, Any]:
    """Remote L40S extraction: verified checkpoint, discovery catalogs, artifacts."""
    import modal as modal_mod
    import torch

    os.environ["ROUTERINTERP_ROOT"] = str(REMOTE_ROOT)
    assert_remote_image_layout(REMOTE_ROOT)
    git_commit_sha = str(payload.get("git_commit_sha") or "")
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    run_id = str(payload.get("run_id") or "")
    if run_id in FULL_EXTRACTION_RUN_IDS and FULL_RUN_DISABLED:
        raise PreflightError("full extraction run is disabled")
    if run_id not in SMOKE_RUN_IDS and run_id not in FULL_EXTRACTION_RUN_IDS:
        raise PreflightError(f"T010 refuses unapproved extraction run {run_id}")
    if not torch.cuda.is_available():
        raise RuntimeError("T010 remote extraction requires CUDA")

    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)

    def _flush() -> None:
        volume.commit()

    artifact = Path(str(payload.get("artifact_dir") or ""))
    if not artifact.is_dir():
        artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    attempt_id = str(payload.get("attempt_id") or "")
    if not attempt_id:
        raise PreflightError("execution-attempt ID required")
    default_out = Path(VOLUME_MOUNT) / volume_output_subdir_for_attempt(attempt_id)
    output = Path(str(payload.get("output_dir") or default_out))
    output.mkdir(parents=True, exist_ok=True)
    lexicon_path = Path(VOLUME_MOUNT) / "t010" / "nrc-vad" / (
        "NRC-VAD-Lexicon-v2.1.txt"
    )
    if lexicon_path.is_file():
        os.environ["ROUTERINTERP_VAD_LEXICON"] = str(lexicon_path)
    primary_rows = payload.get("primary_rows")
    denoising_rows = payload.get("denoising_rows")
    body = run_pretrained_extraction_body(
        run_id=run_id,
        artifact_dir=artifact,
        output_dir=output,
        git_commit_sha=git_commit_sha,
        paid_execution_authorized=True,
        allow_cpu_fixture=False,
        primary_rows=list(primary_rows) if primary_rows else None,
        denoising_rows=list(denoising_rows) if denoising_rows else None,
        persist_fn=_flush,
    )
    body["function_qualname"] = t010_extraction_orchestrator.__qualname__
    body["policy_id"] = POLICY_ID
    body["volume_status_root"] = str(output)
    body["genuinely_detached"] = True
    (output / "remote_payload.json").write_text(
        json.dumps(body, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _flush()
    return body


def get_gpu_runtime(*, run_id: str = R1_RECOVERY_RUN_ID) -> dict[str, Any]:
    global _gpu_runtime
    if _gpu_runtime is not None:
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    require_active_auth(run_id)
    spec = spec_for_run(run_id)
    kwargs = function_kwargs_from_spec(spec)
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    image = _build_image()
    app = modal.App(name=GPU_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **kwargs,
    )(t010_extraction_orchestrator)
    _gpu_runtime = {
        "app": app,
        "image": image,
        "image_id": PINNED_IMAGE_ID,
        "models_volume": volume,
        "orchestrator": registered,
        "job": registered,
        "kwargs": dict(kwargs),
        "resource_spec": spec.__dict__,
        "run_id": run_id,
    }
    return _gpu_runtime


def _upload_verified_lexicon(volume: Any) -> dict[str, Any]:
    """Reuse a matching remote lexicon; reject mismatches; upload only if absent."""
    return stage_verified_lexicon(volume)


def create_detached_app(payload: dict[str, Any]) -> dict[str, Any]:
    """Create the detached Modal app and keep ``app.run(detach=True)`` open."""
    run_id = str(payload.get("run_id") or "")
    if run_id in FULL_EXTRACTION_RUN_IDS and FULL_RUN_DISABLED:
        raise PreflightError("T010 full pretrained extraction remains disabled")
    if not T010_B_R1_PAID_EXECUTION_AUTHORIZED:
        raise PreflightError(
            "T010-B-R1 paid execution is not authorized"
        )
    require_pretrained_extraction_authorization(run_id)
    require_active_auth(run_id)
    assert_checkpoint_acquired()
    git_sha, _tree = require_verified_git_sha(allow_dirty=False)
    payload_sha = str(payload.get("git_commit_sha") or "")
    if payload_sha and payload_sha != git_sha:
        raise PreflightError("payload Git SHA does not match verified HEAD")
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    spec = spec_for_run(run_id)
    watchdog = aggregate_watchdog_seconds(spec)
    expected = (
        FULL_AGGREGATE_WATCHDOG_SECONDS
        if run_id in FULL_EXTRACTION_RUN_IDS
        else SMOKE_AGGREGATE_WATCHDOG_SECONDS
    )
    if abs(watchdog - expected) > 1e-9:
        raise PreflightError(
            f"T010 aggregate watchdog must be {expected} seconds"
        )
    reset_t010_runtime()
    runtime = get_gpu_runtime(run_id=run_id)
    app = runtime["app"]
    volume = runtime["models_volume"]
    volume.hydrate()
    volume.info()
    _upload_verified_lexicon(volume)
    app_id = ""
    try:
        app_id = open_detached_app_context(app)
    except BaseException:
        close_detached_app_context()
        if app_id and is_modal_app_id(app_id):
            stop_and_verify_by_app_id(app_id)
        raise
    return {
        "app_id": app_id,
        "app_name": GPU_APP_NAME,
        "git_commit_sha": git_sha,
        "detached": True,
        "contacted_modal": True,
        "app_run_context_active": True,
        "aggregate_watchdog_seconds": watchdog,
        "resource_spec": spec.__dict__,
        "function_kwargs": function_kwargs_from_spec(spec),
    }


def spawn_detached_extraction(payload: dict[str, Any]) -> dict[str, Any]:
    """Spawn only while the detached app.run context remains active."""
    require_running_app_context()
    if not _detached_app_id:
        raise PreflightError("cannot spawn before Modal app creation")
    run_id = str(payload.get("run_id") or R1_RECOVERY_RUN_ID)
    runtime = get_gpu_runtime(run_id=run_id)
    app_id = _detached_app_id
    try:
        call = runtime["orchestrator"].spawn(payload)
        call_id = str(call.object_id)
    except BaseException:
        close_detached_app_context()
        stop_and_verify_by_app_id(app_id)
        raise
    launch = {
        "status": "detached_running",
        "task_id": TASK_ID,
        "run_id": run_id,
        "app_id": app_id,
        "app_name": GPU_APP_NAME,
        "function_call_id": call_id,
        "git_commit_sha": str(payload.get("git_commit_sha") or ""),
        "detached": True,
        "genuinely_detached": True,
        "image_id": runtime.get("image_id"),
        "policy_id": POLICY_ID,
        "aggregate_watchdog_seconds": (
            FULL_AGGREGATE_WATCHDOG_SECONDS
            if run_id in FULL_EXTRACTION_RUN_IDS
            else SMOKE_AGGREGATE_WATCHDOG_SECONDS
        ),
        "resource_spec": runtime.get("resource_spec"),
        "function_kwargs": runtime.get("kwargs"),
        "launched_at_utc": datetime.now(UTC).isoformat(),
        "no_automatic_retries": True,
        "full_run_disabled": FULL_RUN_DISABLED,
        "contacted_modal": True,
    }
    attempt_id = str(payload.get("attempt_id") or "")
    if not attempt_id:
        raise PreflightError("execution-attempt ID required")
    evidence = (
        repo_root() / "execution_records" / "t010_b_r1" / attempt_id
    )
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "detached_launch.json").write_text(
        json.dumps(launch, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return launch


def submit_detached_extraction(payload: dict[str, Any]) -> dict[str, Any]:
    """Refuse unmonitored submission. Lifecycle registers the app ID first."""
    del payload
    raise PreflightError(
        "T010 submission requires execute_extraction_lifecycle so the "
        "independent monitor registers the Modal app ID before spawn"
    )


def poll_function_call(
    function_call_id: str,
    *,
    timeout_seconds: float | None = None,
) -> Any:
    from modal.functions import FunctionCall

    return FunctionCall.from_id(function_call_id).get(timeout=timeout_seconds)


def launch_detached_t010(
    authorization: Authorization | None = None,
    *,
    payload: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    del authorization, payload, run_id
    raise PreflightError(
        "T010 launch requires execute_extraction_lifecycle so the "
        "independent monitor registers the Modal app ID before spawn"
    )


def t010_cpu_integration_orchestrator(payload: dict[str, Any]) -> dict[str, Any]:
    """Remote CPU integration on the GPU image layout. No CUDA weights."""
    import modal as modal_mod

    os.environ["ROUTERINTERP_ROOT"] = str(REMOTE_ROOT)
    os.environ["ROUTERINTERP_REQUIRE_REMOTE_LAYOUT"] = "1"
    layout = assert_remote_image_layout(REMOTE_ROOT)
    git_commit_sha = str(payload.get("git_commit_sha") or "")
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    run_id = str(payload.get("run_id") or "")
    if run_id != R7_CPU_RUN_ID:
        raise PreflightError(f"CPU integration run_id must be {R7_CPU_RUN_ID}")
    attempt_id = str(payload.get("attempt_id") or "")
    if not attempt_id:
        raise PreflightError("execution-attempt ID required")
    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    artifact = Path(str(payload.get("artifact_dir") or ""))
    if not artifact.is_dir():
        artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    output = Path(VOLUME_MOUNT) / volume_cpu_output_subdir(attempt_id)
    output.mkdir(parents=True, exist_ok=True)
    lexicon_path = Path(VOLUME_MOUNT) / "t010" / "nrc-vad" / (
        "NRC-VAD-Lexicon-v2.1.txt"
    )
    if not lexicon_path.is_file():
        raise FileNotFoundError(f"remote NRC lexicon missing: {lexicon_path}")
    os.environ["ROUTERINTERP_VAD_LEXICON"] = str(lexicon_path)
    primary_rows = payload.get("primary_rows")
    denoising_rows = payload.get("denoising_rows")
    if not primary_rows or not denoising_rows:
        raise PreflightError(
            "CPU integration requires discovery smoke rows in the payload; "
            "sealed test narratives are not opened"
        )
    body = run_cpu_integration_body(
        git_commit_sha=git_commit_sha,
        attempt_id=attempt_id,
        artifact_dir=artifact,
        output_dir=output,
        primary_rows=list(primary_rows),
        denoising_rows=list(denoising_rows),
        root=REMOTE_ROOT,
    )
    body["function_qualname"] = t010_cpu_integration_orchestrator.__qualname__
    body["layout"] = layout
    body["volume_status_root"] = str(output)
    body["image_id"] = PINNED_IMAGE_ID
    volume.commit()
    return body


def get_cpu_runtime() -> dict[str, Any]:
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    if not T010_R7_CPU_INTEGRATION_AUTHORIZED:
        raise PreflightError("T010-R7 CPU integration is not authorized")
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    image = _build_image()
    app = modal.App(name=CPU_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **CPU_KWARGS,
    )(t010_cpu_integration_orchestrator)
    _cpu_runtime = {
        "app": app,
        "image": image,
        "image_id": PINNED_IMAGE_ID,
        "models_volume": volume,
        "orchestrator": registered,
        "kwargs": dict(CPU_KWARGS),
        "resource_spec": CPU_SPEC.__dict__,
    }
    return _cpu_runtime


def execute_cpu_integration_once(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the CPU integration job once. Automatic retries are forbidden."""
    if not T010_R7_CPU_INTEGRATION_AUTHORIZED:
        raise PreflightError("T010-R7 CPU integration is not authorized")
    if CPU_KWARGS.get("retries") != 0:
        raise PreflightError("automatic retries are forbidden")
    if "gpu" in CPU_KWARGS:
        raise PreflightError("CPU integration must not request a GPU")
    git_sha, _tree = require_verified_git_sha(allow_dirty=False)
    payload_sha = str(payload.get("git_commit_sha") or "")
    if payload_sha and payload_sha != git_sha:
        raise PreflightError("payload Git SHA does not match verified HEAD")
    reset_t010_runtime()
    runtime = get_cpu_runtime()
    app = runtime["app"]
    volume = runtime["models_volume"]
    volume.hydrate()
    volume.info()
    _upload_verified_lexicon(volume)
    started = datetime.now(UTC)
    app_id = ""
    result: dict[str, Any] | None = None
    error: BaseException | None = None
    try:
        with app.run():
            app_id = str(getattr(app, "app_id", "") or "")
            result = runtime["orchestrator"].remote(payload)
    except BaseException as exc:
        error = exc
    wall = (datetime.now(UTC) - started).total_seconds()
    stop: dict[str, Any] | None = None
    if app_id:
        from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id

        try:
            stop = stop_and_verify_by_app_id(app_id)
        except Exception as stop_exc:  # noqa: BLE001
            stop = {
                "ok": False,
                "error_type": type(stop_exc).__name__,
                "error": str(stop_exc),
                "app_id": app_id,
            }
    report = {
        "ok": bool(error is None and result and result.get("ok")),
        "app_id": app_id or None,
        "git_commit_sha": git_sha,
        "result": result,
        "error_type": type(error).__name__ if error else None,
        "error": str(error) if error else None,
        "wall_seconds": wall,
        "gpu_jobs_executed": False,
        "retries": 0,
        "resource_spec": CPU_SPEC.__dict__,
        "kwargs": dict(CPU_KWARGS),
        "termination": stop,
        "contacted_modal": True,
        "run_id": R7_CPU_RUN_ID,
    }
    if error is not None:
        report["ok"] = False
    return report
