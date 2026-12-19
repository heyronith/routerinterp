"""Modal CPU analysis app for T012-B observational routing associations."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r2.t010_reuse import (
    VOLUME_MOUNT,
    poll_function_call,
)
from routerinterp.representations.t012.analysis import analyze_from_directories
from routerinterp.representations.t012.authorization import (
    cpu_analysis_execution_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t012.spec import (
    ANALYSIS_CPU_APP_NAME,
    ANALYSIS_CPU_CORES,
    ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
    ANALYSIS_CPU_MEMORY_GIB,
    CPU_ANALYSIS_EXECUTE_ENV,
    CPU_ROUTING_ANALYSIS_AUTHORIZED,
    FROZEN_DIRECTIONS_RELPATH,
    MODELS_VOLUME_NAME,
    N_BOOTSTRAP,
    PARENT_T011_R1,
    PARENT_T011_R2,
    PILOT_SAMPLE_RELPATH,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    ROUTING_ANALYSIS_RUN_ID,
    TASK_ID,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = ANALYSIS_CPU_APP_NAME

CPU_SPEC = ResourceSpec(
    cpu_cores=ANALYSIS_CPU_CORES,
    memory_gib=ANALYSIS_CPU_MEMORY_GIB,
    gpu=None,
    max_runtime_seconds=ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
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
CPU_KWARGS = function_kwargs_from_spec(CPU_SPEC)

_detached_app_id: str | None = None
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
        .add_local_file(
            FROZEN_DIRECTIONS_RELPATH,
            remote_path=f"/root/{FROZEN_DIRECTIONS_RELPATH}",
        )
        .add_local_file(
            PILOT_SAMPLE_RELPATH,
            remote_path=f"/root/{PILOT_SAMPLE_RELPATH}",
        )
        .add_local_file(
            "tests/fixtures/t011_r2_pilot_discovery_rows.json",
            remote_path="/root/tests/fixtures/t011_r2_pilot_discovery_rows.json",
        )
    )


def t012_b_cpu_analysis_worker(payload: dict[str, Any]) -> dict[str, Any]:
    os.environ[CPU_ANALYSIS_EXECUTE_ENV] = "1"
    auth = verify_worker_authorization(payload)
    if not cpu_analysis_execution_permitted():
        raise PreflightError("CPU analysis gate refused after auth verify")
    n_bootstrap = int(payload.get("n_bootstrap") or N_BOOTSTRAP)
    if n_bootstrap != N_BOOTSTRAP:
        raise PreflightError(
            f"refusing n_bootstrap={n_bootstrap}; production requires {N_BOOTSTRAP}"
        )
    routing_dir = Path(str(payload["routing_dir"]))
    activations_dir = Path(str(payload.get("activations_dir") or routing_dir))
    output_dir = Path(str(payload["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get("ROUTERINTERP_ROOT") or "/root")
    analysis = analyze_from_directories(
        routing_dir=routing_dir,
        activations_dir=activations_dir,
        root=root,
        n_bootstrap=n_bootstrap,
        allow_test_bootstrap=False,
    )
    out_path = output_dir / "analyze.json"
    out_path.write_text(
        json.dumps(analysis, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    summary = {
        "ok": True,
        "task": TASK_ID,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "authorization": auth,
        "n_bootstrap": n_bootstrap,
        "n_records": analysis.get("n_records"),
        "median_across_layers_observed_spearman": analysis.get(
            "median_across_layers_observed_spearman"
        ),
        "technical_router_visibility": analysis.get("technical_router_visibility"),
        "positive_scientific_association": analysis.get(
            "positive_scientific_association"
        ),
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "output_path": str(out_path),
        "parents": {"t011_r1": PARENT_T011_R1, "t011_r2": PARENT_T011_R2},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


_cpu_runtime: dict[str, Any] | None = None


def get_cpu_runtime() -> dict[str, Any]:
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal is not installed")
    if not CPU_ROUTING_ANALYSIS_AUTHORIZED:
        raise PreflightError("CPU analysis launch refused: not authorized")
    image = build_image()
    volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=False)
    app = modal.App(name=APP_NAME)
    registered = app.function(
        image=image,
        cpu=CPU_SPEC.cpu_cores,
        memory=int(CPU_SPEC.memory_gib * 1024),
        timeout=int(CPU_SPEC.max_runtime_seconds),
        retries=0,
        volumes={VOLUME_MOUNT: volume},
        env={
            CPU_ANALYSIS_EXECUTE_ENV: "1",
            "ROUTERINTERP_ROOT": "/root",
        },
    )(t012_b_cpu_analysis_worker)
    _cpu_runtime = {"app": app, "orchestrator": registered, "volume": volume}
    return _cpu_runtime


def launch_detached_cpu_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal is not installed")
    if not CPU_ROUTING_ANALYSIS_AUTHORIZED:
        raise PreflightError("CPU analysis launch refused: not authorized")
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
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "detached": True,
        "poll_helper": poll_function_call.__module__,
    }
