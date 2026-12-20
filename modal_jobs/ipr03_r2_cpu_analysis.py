"""Modal CPU analysis app for IPR-03-R2 — genuine worker; launch gated."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.ipr03_r2.authorization import require_cpu_authorized
from routerinterp.representations.ipr03_r2.cpu_worker import cpu_analysis_worker
from routerinterp.representations.ipr03_r2.spec import (
    CPU_APP_NAME,
    CPU_CORES,
    CPU_MEMORY_GIB,
    CPU_TIMEOUT_SECONDS,
    MODAL_VOLUME_MOUNT,
    MODAL_VOLUME_NAME,
    TASK_ID,
)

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

_detached_app_id: str | None = None
_app_run_cm: Any | None = None
_app_run_active = False
_cpu_runtime: dict[str, Any] | None = None


def close_detached_app_context() -> None:
    global _app_run_cm, _app_run_active
    cm = _app_run_cm
    _app_run_cm = None
    _app_run_active = False
    if cm is not None:
        cm.__exit__(None, None, None)


def open_detached_app_context(app: Any) -> str:
    global _app_run_cm, _app_run_active, _detached_app_id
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
    _detached_app_id = app_id
    return app_id


def build_image() -> Any:
    if modal is None:
        raise RuntimeError("modal is not installed")
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5")
        .pip_install(
            "torch==2.6.0",
            index_url="https://download.pytorch.org/whl/cpu",
        )
        .env(
            {
                "PYTHONPATH": "/root/src",
                "ROUTERINTERP_ROOT": "/root",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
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
        cpu=CPU_SPEC.cpu_cores,
        memory=int(CPU_SPEC.memory_gib * 1024),
        timeout=int(CPU_SPEC.max_runtime_seconds),
        retries=0,
        volumes={MODAL_VOLUME_MOUNT: volume},
        env={"ROUTERINTERP_ROOT": "/root"},
    )(cpu_analysis_worker)
    _cpu_runtime = {
        "app": app,
        "orchestrator": registered,
        "volume": volume,
        "kwargs": kwargs,
    }
    return _cpu_runtime


def launch_detached_cpu_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    """Detached launcher. Refuses only when unauthorized — no placeholder branch."""
    if modal is None:
        raise RuntimeError("modal is not installed")
    require_cpu_authorized()
    global _cpu_runtime
    close_detached_app_context()
    _cpu_runtime = None
    runtime = get_cpu_runtime()
    app = runtime["app"]
    volume = runtime["volume"]
    volume.hydrate()
    volume.info()
    app_id = open_detached_app_context(app)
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
    }


def run_cpu_worker_local(payload: dict[str, Any]) -> dict[str, Any]:
    """In-process worker entry (tests / mocked authorization)."""
    return cpu_analysis_worker(payload)
