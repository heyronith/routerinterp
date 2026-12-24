"""Modal GPU entry for IPR-03 prospective evaluation. Paid execution remains refused."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec, repo_root
from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id
from routerinterp.fidelity.calibration_runtime import (
    attach_current_source_to_existing_image,
)
from routerinterp.representations.ipr03_prospective.authorization import (
    PROSPECTIVE_EXECUTE_ENV,
    require_prospective_authorized,
)
from routerinterp.representations.ipr03_prospective.spec import (
    EVALUATION_STAGE,
    GPU_APP_NAME,
    GPU_SCALEDOWN_WINDOW_SECONDS,
    GPU_STARTUP_OVERHEAD_SECONDS,
    GPU_TIMEOUT_SECONDS,
    GPU_TYPE,
    MODAL_OUTPUT_DIR,
    MODAL_VOLUME_MOUNT,
    MODAL_VOLUME_NAME,
    N_PROMPTS_PER_INVOCATION,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    PINNED_PATH_C_IMAGE_ID,
    PREFLIGHT_STAGE,
    TASK_ID,
)
from routerinterp.representations.ipr03_prospective.worker import (
    run_preflight_worker,
    run_prospective_worker,
)
from routerinterp.representations.ipr03_r4.benchmark import (
    DISCOVERY_EVIDENCE,
    DISCOVERY_TEXT_FILE,
    EVIDENCE_MANIFEST,
)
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
    max_runtime_seconds=GPU_TIMEOUT_SECONDS,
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


def _commit_prospective_volume() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal is not installed")
    volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
    volume.commit()
    return {"ok": True, "committed": True, "volume": MODAL_VOLUME_NAME}


def gpu_prospective_worker(payload: dict[str, Any]) -> dict[str, Any]:
    require_prospective_authorized()
    stage = payload.get("stage")
    if stage not in {PREFLIGHT_STAGE, EVALUATION_STAGE}:
        raise PreflightError(
            "prospective GPU worker requires preflight or evaluation stage"
        )
    if payload.get("t013") or payload.get("sealed_test"):
        raise PreflightError("prospective worker refuses T013 and sealed-test access")
    prepared = dict(payload)
    invocation_id = str(prepared.get("invocation_id") or "")
    if not invocation_id:
        raise PreflightError("prospective GPU worker requires invocation_id")
    prepared.setdefault("output_dir", f"{MODAL_OUTPUT_DIR}/{invocation_id}")
    prepared.setdefault("root", "/root")
    prepared.setdefault("model_path", f"{MODAL_VOLUME_MOUNT}/moe_huginn/500b")
    if stage == PREFLIGHT_STAGE:
        prepared.setdefault("prompt_count", N_PROSPECTIVE_EVALUATION_PROMPTS)
        prepared["prompt_start"] = 0
    else:
        prepared.setdefault("prompt_count", N_PROMPTS_PER_INVOCATION)
    try:
        if stage == PREFLIGHT_STAGE:
            result = run_preflight_worker(
                prepared, require_paid_authorization=True
            )
        else:
            result = run_prospective_worker(
                prepared, require_paid_authorization=True
            )
        result["volume_commit"] = _commit_prospective_volume()
        return result
    except Exception:
        try:
            _commit_prospective_volume()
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


def packaged_discovery_inputs() -> tuple[tuple[str, str, str], ...]:
    """Authenticated discovery artifacts required by the remote worker."""
    return (
        ("src", "/root/src", "directory"),
        ("modal_jobs", "/root/modal_jobs", "directory"),
        ("configs", "/root/configs", "directory"),
        ("pyproject.toml", "/root/pyproject.toml", "file"),
        (str(DISCOVERY_EVIDENCE), f"/root/{DISCOVERY_EVIDENCE}", "directory"),
        (str(DISCOVERY_TEXT_FILE), f"/root/{DISCOVERY_TEXT_FILE}", "file"),
        (str(EVIDENCE_MANIFEST), f"/root/{EVIDENCE_MANIFEST}", "file"),
        (
            "execution_records/ipr_03_calibration/production/retrieved/outputs/"
            "policy_evidence/bf16_incumbent/direction.json",
            "/root/execution_records/ipr_03_calibration/production/retrieved/"
            "outputs/policy_evidence/bf16_incumbent/direction.json",
            "file",
        ),
        (
            "execution_records/ipr_03_calibration_prep/prompt_partitions.json",
            "/root/execution_records/ipr_03_calibration_prep/prompt_partitions.json",
            "file",
        ),
    )


def build_image() -> Any:
    """Reuse the validated Path-C pinned image and package discovery inputs."""
    if modal is None:
        raise RuntimeError("modal is not installed")
    root = repo_root()
    image = modal.Image.from_id(PINNED_PATH_C_IMAGE_ID)
    image = attach_current_source_to_existing_image(image)
    for relative, remote, kind in packaged_discovery_inputs():
        local = root / relative
        if kind == "directory":
            if not local.is_dir():
                raise PreflightError(f"packaged discovery directory missing: {local}")
            image = image.add_local_dir(str(local), remote_path=remote)
        else:
            if not local.is_file():
                raise PreflightError(f"packaged discovery file missing: {local}")
            image = image.add_local_file(str(local), remote_path=remote)
    return image


def get_gpu_runtime() -> dict[str, Any]:
    global _gpu_runtime
    if _gpu_runtime is not None:
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal is not installed")
    require_prospective_authorized()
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
            PROSPECTIVE_EXECUTE_ENV: "1",
        },
    )(gpu_prospective_worker)
    _gpu_runtime = {"app": app, "orchestrator": registered, "volume": volume}
    return _gpu_runtime


def launch_detached_gpu_prospective(payload: dict[str, Any]) -> dict[str, Any]:
    require_prospective_authorized()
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
        "not_t013_science": True,
        "pinned_image_id": PINNED_PATH_C_IMAGE_ID,
        "billing": {"status": "pending_capture_after_termination"},
        "retrieve": {"status": "pending_after_termination"},
        "stop_and_verify": stop_and_verify_by_app_id.__name__,
        "monitor": poll_function_call.__name__,
    }


def monitor_gpu_prospective(function_call_id: str, *, timeout_seconds: float) -> Any:
    return poll_function_call(function_call_id, timeout_seconds=timeout_seconds)


def stop_and_verify(app_id: str) -> dict[str, Any]:
    return stop_and_verify_by_app_id(app_id)
