"""Modal CPU analysis for IPR-03-R4 — lifecycle + resource kwargs + auth env."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id
from routerinterp.representations.ipr03_r2.authorization import (
    CPU_ANALYSIS_EXECUTE_ENV,
    PAID_EXECUTE_ENV,
    require_cpu_authorized,
)
from routerinterp.representations.ipr03_r2.cpu_worker import cpu_analysis_worker
from routerinterp.representations.ipr03_r4.spec import (
    CPU_APP_NAME,
    CPU_CORES,
    CPU_MEMORY_GIB,
    CPU_TIMEOUT_SECONDS,
    MODAL_VOLUME_MOUNT,
    MODAL_VOLUME_NAME,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import poll_function_call

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = CPU_APP_NAME

CPU_SPEC = ResourceSpec(
    cpu_cores=CPU_CORES,
    memory_gib=CPU_MEMORY_GIB,
    gpu=None,
    max_runtime_seconds=CPU_TIMEOUT_SECONDS,
    startup_overhead_seconds=300.0,
    scaledown_window_seconds=10.0,
    startup_timeout_seconds=300.0,
    max_containers=1,
    min_containers=0,
    retries=0,
    network_egress_gib=1.0,
    storage_gib_months=2.0,
    single_use_containers=True,
)

_cpu_runtime: dict[str, Any] | None = None
_app_run_cm: Any | None = None
_app_run_active = False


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


def build_image() -> Any:
    if modal is None:
        raise RuntimeError("modal is not installed")
    # CPU analysis image: torch CPU + project sources (activations on volume)
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5", "scikit-learn==1.6.1")
        .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
        .env(
            {
                "PYTHONPATH": "/root/src",
                "ROUTERINTERP_ROOT": "/root",
            }
        )
        .add_local_dir("src", remote_path="/root/src")
        .add_local_dir("configs", remote_path="/root/configs")
        .add_local_file("pyproject.toml", remote_path="/root/pyproject.toml")
    )


def get_cpu_runtime() -> dict[str, Any]:
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal is not installed")
    require_cpu_authorized()
    image = build_image()
    volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
    app = modal.App(name=APP_NAME)
    kwargs = function_kwargs_from_spec(CPU_SPEC)
    registered = app.function(
        image=image,
        **kwargs,
        volumes={MODAL_VOLUME_MOUNT: volume},
        env={
            "ROUTERINTERP_ROOT": "/root",
            PAID_EXECUTE_ENV: "1",
            CPU_ANALYSIS_EXECUTE_ENV: "1",
        },
    )(cpu_analysis_worker)
    _cpu_runtime = {"app": app, "orchestrator": registered, "volume": volume}
    return _cpu_runtime


def launch_detached_cpu_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal is not installed")
    require_cpu_authorized()
    global _cpu_runtime
    close_detached_app_context()
    _cpu_runtime = None
    runtime = get_cpu_runtime()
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
        "billing": {"status": "pending_capture_after_termination"},
        "retrieve": {"status": "pending_after_termination"},
        "stop_and_verify": stop_and_verify_by_app_id.__name__,
        "monitor": poll_function_call.__name__,
    }


def monitor_cpu_analysis(function_call_id: str, *, timeout_seconds: float) -> Any:
    return poll_function_call(function_call_id, timeout_seconds=timeout_seconds)


def stop_and_verify(app_id: str) -> dict[str, Any]:
    return stop_and_verify_by_app_id(app_id)
