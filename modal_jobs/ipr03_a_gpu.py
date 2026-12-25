"""Modal GPU entry for the IPR-03-A exploratory pilot."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec, repo_root
from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id
from routerinterp.fidelity.calibration_runtime import (
    attach_current_source_to_existing_image,
)
from routerinterp.representations.ipr03_a.authorization import (
    PILOT_EXECUTE_ENV,
    refuse_paid_execution,
    require_paid_authorized,
)
from routerinterp.representations.ipr03_a.identity import require_canonical_invocation
from routerinterp.representations.ipr03_a.packaging import (
    production_packaging_manifest,
    verify_production_package,
)
from routerinterp.representations.ipr03_a.spec import (
    GPU_APP_NAME,
    GPU_SCALEDOWN_WINDOW_SECONDS,
    GPU_STARTUP_OVERHEAD_SECONDS,
    GPU_TYPE,
    MODAL_OUTPUT_DIR,
    MODAL_VOLUME_MOUNT,
    MODAL_VOLUME_NAME,
    PAID_EXECUTION_AUTHORIZED,
    PINNED_PATH_C_IMAGE_ID,
    PROPOSED_FUNCTION_TIMEOUT_SECONDS,
    TASK_ID,
)
from routerinterp.representations.ipr03_a.worker import run_path_c_worker
from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV
from routerinterp.representations.t011_r2.t010_reuse import poll_function_call

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = GPU_APP_NAME

GPU_SPEC = ResourceSpec(
    cpu_cores=4.0,
    memory_gib=48.0,
    gpu=GPU_TYPE,
    max_runtime_seconds=PROPOSED_FUNCTION_TIMEOUT_SECONDS,
    startup_overhead_seconds=GPU_STARTUP_OVERHEAD_SECONDS,
    scaledown_window_seconds=GPU_SCALEDOWN_WINDOW_SECONDS,
    startup_timeout_seconds=GPU_STARTUP_OVERHEAD_SECONDS,
    max_containers=1,
    min_containers=0,
    retries=0,
    network_egress_gib=2.0,
    storage_gib_months=2.0,
    single_use_containers=True,
)

_gpu_runtime: dict[str, Any] | None = None
_app_run_cm: Any | None = None
_app_run_active = False


def _commit_pilot_volume() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal is not installed")
    volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
    volume.commit()
    return {"ok": True, "committed": True, "volume": MODAL_VOLUME_NAME}


def gpu_pilot_worker(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("sealed_test"):
        raise PreflightError("exploratory pilot refuses sealed-test access")
    require_paid_authorized()
    verify_production_package(Path(payload.get("root") or "/root"))
    prepared = dict(payload)
    invocation = require_canonical_invocation(prepared)
    invocation_id = str(invocation["invocation_id"])
    prepared["prompt_start"] = int(invocation["prompt_start"])
    prepared["prompt_count"] = int(invocation["prompt_count"])
    prepared.setdefault("output_dir", f"{MODAL_OUTPUT_DIR}/{invocation_id}")
    prepared.setdefault("root", "/root")
    prepared.setdefault("model_path", f"{MODAL_VOLUME_MOUNT}/moe_huginn/500b")
    if prepared.get("directions") is not None:
        raise PreflightError("production GPU worker refuses caller-supplied directions")
    try:
        result = run_path_c_worker(prepared, require_paid_authorization=True)
        result["volume_commit"] = _commit_pilot_volume()
        return result
    except Exception:
        try:
            _commit_pilot_volume()
        except Exception:
            pass
        raise


def close_detached_app_context() -> None:
    global _app_run_cm, _app_run_active
    cm = _app_run_cm
    _app_run_cm = None
    _app_run_active = False
    if cm is not None:
        cm.__exit__(None, None, None)


def open_detached_app_context(app: Any) -> str:
    global _app_run_cm, _app_run_active
    from routerinterp.execution.modal_cancel import is_modal_app_id

    if _app_run_active:
        raise PreflightError("detached app.run context is already active")
    cm = app.run(detach=True)
    cm.__enter__()
    _app_run_cm = cm
    _app_run_active = True
    app_id = str(getattr(app, "app_id", "") or "")
    if not is_modal_app_id(app_id):
        close_detached_app_context()
        raise RuntimeError(f"missing Modal app_id after detach: {app_id!r}")
    return app_id


def packaged_pilot_inputs() -> tuple[tuple[str, str, str], ...]:
    """Package exactly the authoritative production manifest."""
    rows: list[tuple[str, str, str]] = []
    for item in production_packaging_manifest()["files"]:
        relative = str(item["path"])
        rows.append((relative, f"/root/{relative}", "file"))
    return tuple(rows)


def build_image() -> Any:
    """Reuse the validated Path-C pinned image and package pilot inputs."""
    if modal is None:
        raise RuntimeError("modal is not installed")
    root = repo_root()
    verify_production_package(root)
    image = modal.Image.from_id(PINNED_PATH_C_IMAGE_ID)
    image = attach_current_source_to_existing_image(image)
    for relative, remote, kind in packaged_pilot_inputs():
        local = root / relative
        if kind != "file" or not local.is_file():
            raise PreflightError(f"packaged pilot file missing: {local}")
        image = image.add_local_file(str(local), remote_path=remote)
    return image


def get_gpu_runtime() -> dict[str, Any]:
    global _gpu_runtime
    if _gpu_runtime is not None:
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal is not installed")
    require_paid_authorized()
    image = build_image()
    volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
    app = modal.App(name=APP_NAME)
    kwargs = function_kwargs_from_spec(GPU_SPEC)
    registered = app.function(
        image=image,
        **kwargs,
        volumes={MODAL_VOLUME_MOUNT: volume},
        env={
            "ROUTERINTERP_ROOT": "/root",
            PAID_EXECUTE_ENV: "1",
            PILOT_EXECUTE_ENV: "1",
        },
    )(gpu_pilot_worker)
    _gpu_runtime = {"app": app, "orchestrator": registered, "volume": volume}
    return _gpu_runtime


def _pytest_isolation_active() -> bool:
    return (
        os.environ.get("PYTEST_CURRENT_TEST") is not None
        or os.environ.get("ROUTERINTERP_TEST_ISOLATION") == "1"
        or "pytest" in sys.modules
    )


def launch_detached_gpu_pilot(payload: dict[str, Any]) -> dict[str, Any]:
    if _pytest_isolation_active():
        raise PreflightError(
            "IPR-03-A paid execution is refused under pytest; "
            "GPU launch is fail-closed"
        )
    if not PAID_EXECUTION_AUTHORIZED:
        refuse_paid_execution()
    require_paid_authorized()
    if modal is None:
        raise RuntimeError("modal is not installed")
    global _gpu_runtime
    close_detached_app_context()
    _gpu_runtime = None
    runtime = get_gpu_runtime()
    volume = runtime["volume"]
    volume.hydrate()
    volume.info()
    app_id = open_detached_app_context(runtime["app"])
    try:
        call = runtime["orchestrator"].spawn(payload)
        function_call_id = str(
            getattr(call, "object_id", None) or getattr(call, "call_id", "") or call
        )
        if not function_call_id:
            raise RuntimeError("Modal spawn returned no function_call_id")
    except BaseException:
        close_detached_app_context()
        raise
    return {
        "ok": True,
        "app_id": app_id,
        "function_call_id": function_call_id,
        "app_name": APP_NAME,
        "task": TASK_ID,
        "detached": True,
        "placeholder": False,
        "pinned_image_id": PINNED_PATH_C_IMAGE_ID,
        "timeout_seconds": PROPOSED_FUNCTION_TIMEOUT_SECONDS,
        "billing": {"status": "pending_capture_after_termination"},
        "retrieve": {"status": "pending_after_termination"},
        "stop_and_verify": stop_and_verify_by_app_id.__name__,
        "monitor": poll_function_call.__name__,
    }


def packaged_image_id() -> str:
    return PINNED_PATH_C_IMAGE_ID


def monitor_gpu_pilot(function_call_id: str, *, timeout_seconds: float) -> Any:
    return poll_function_call(function_call_id, timeout_seconds=timeout_seconds)


def stop_and_verify(app_id: str) -> dict[str, Any]:
    return stop_and_verify_by_app_id(app_id)
