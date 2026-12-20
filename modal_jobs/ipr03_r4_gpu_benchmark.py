"""Target-hardware GPU benchmark registration and detached launch.

The default launch uses ProductionModalBackend with the registered spawn
function. Paid execution remains disabled until benchmark authorization.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.fidelity.calibration_runtime import (
    attach_current_source_to_existing_image,
)
from routerinterp.representations.ipr03_r2.authorization import (
    BENCHMARK_EXECUTE_ENV,
    PAID_EXECUTE_ENV,
    require_benchmark_authorized,
)
from routerinterp.representations.ipr03_r4.benchmark import (
    DISCOVERY_EVIDENCE,
    DISCOVERY_TEXT_FILE,
    EVIDENCE_MANIFEST,
    GPU_BENCHMARK_CEILING_USD,
    GPU_BENCHMARK_TIMEOUT_SECONDS,
    GPU_HOURLY_USD,
    GPU_SEQUENCE_LENGTHS,
    GPU_TYPE,
    ROUTING_MANIFEST,
    VOLUME_MOUNT,
    benchmark_gpu_workload,
    load_authenticated_discovery,
    local_execution_git_sha,
    memory_consumption,
    output_path,
    persist_benchmark_failure,
    persist_benchmark_output,
    verify_runtime_inventory,
)
from routerinterp.representations.ipr03_r4.lifecycle import (
    ProductionModalBackend,
    execute_lifecycle,
)
from routerinterp.representations.ipr03_r4.spec import (
    GPU_BENCHMARK_APP_NAME,
    MODAL_VOLUME_NAME,
    PINNED_PATH_C_IMAGE_ID,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import resolve_model_artifact_dir

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = GPU_BENCHMARK_APP_NAME

GPU_BENCHMARK_SPEC = ResourceSpec(
    cpu_cores=4.0,
    memory_gib=48.0,
    gpu=GPU_TYPE,
    max_runtime_seconds=GPU_BENCHMARK_TIMEOUT_SECONDS,
    startup_overhead_seconds=300.0,
    scaledown_window_seconds=10.0,
    startup_timeout_seconds=300.0,
    max_containers=1,
    min_containers=0,
    retries=0,
    network_egress_gib=2.0,
    storage_gib_months=1.0,
    single_use_containers=True,
)


def run_gpu_benchmark_remote(payload: dict[str, Any]) -> dict[str, Any]:
    require_benchmark_authorized()
    try:
        return _run_gpu_benchmark(payload)
    except Exception as exc:
        run_id = str(payload.get("run_id") or "")
        if run_id:
            persist_benchmark_failure(kind="gpu", run_id=run_id, exc=exc)
        raise


def _run_gpu_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r4.engineering_model import (
        load_verified_path_c_engineering_model,
    )

    run_id = str(payload.get("run_id") or "")
    remote = output_path("gpu", run_id)
    inventory = verify_runtime_inventory("gpu")
    data = load_authenticated_discovery()
    artifact = resolve_model_artifact_dir(
        payload.get("model_path"),
        volume_mount=VOLUME_MOUNT,
        require_exists=True,
    )
    started = time.perf_counter()
    model = load_verified_path_c_engineering_model(str(artifact))
    load_seconds = time.perf_counter() - started
    measured = benchmark_gpu_workload(
        model,
        token_batches=data["token_batches"],
        sequence_lengths=GPU_SEQUENCE_LENGTHS,
        n_packs_per_length=int(payload.get("n_packs_per_length") or 2),
    )
    load_meta = dict(getattr(model, "load_meta", {}) or {})
    checkpoint_provenance = {
        key: load_meta.get(key)
        for key in (
            "checkpoint_id",
            "hub_revision",
            "manifest_sha256",
            "provenance_binding",
        )
    }
    sequence_rows = measured.get("sequence_lengths") or []
    result = {
        **measured,
        "task": TASK_ID,
        "benchmark_task": "IPR-03-R4.2-D",
        "app_name": APP_NAME,
        "run_id": run_id,
        "output_path": remote,
        "execution_git_sha": payload.get("execution_git_sha"),
        "memory_consumption": memory_consumption(include_gpu=True),
        "model_artifact": str(artifact),
        "model_load_overhead_seconds": load_seconds,
        "checkpoint_provenance": checkpoint_provenance,
        "total_condition_forwards": int(getattr(model, "n_condition_forwards", 0)),
        "condition_forwards_by_sequence_length": {
            str(row["sequence_length"]): row["n_condition_forwards"]
            for row in sequence_rows
        },
        "pinned_image_id": PINNED_PATH_C_IMAGE_ID,
        "env": BENCHMARK_EXECUTE_ENV,
    }
    inventory["model_artifact"] = {
        "path": str(artifact),
        "present": Path(artifact).exists(),
        "source": "modal_volume",
    }
    persisted = persist_benchmark_output(
        kind="gpu",
        run_id=run_id,
        result=result,
        inventory=inventory,
    )
    return {**result, "persisted": persisted, "status": "completed"}


def image_contents() -> list[dict[str, str]]:
    return [
        {"local": "src/routerinterp", "remote": "/root/routerinterp", "kind": "python"},
        {"local": "src", "remote": "/root/src", "kind": "directory"},
        {"local": "modal_jobs", "remote": "/root/modal_jobs", "kind": "directory"},
        {"local": "configs", "remote": "/root/configs", "kind": "directory"},
        {"local": "pyproject.toml", "remote": "/root/pyproject.toml", "kind": "file"},
        {
            "local": str(DISCOVERY_EVIDENCE),
            "remote": f"/root/{DISCOVERY_EVIDENCE}",
            "kind": "directory",
        },
        {
            "local": str(ROUTING_MANIFEST),
            "remote": f"/root/{ROUTING_MANIFEST}",
            "kind": "file",
        },
        {
            "local": str(DISCOVERY_TEXT_FILE),
            "remote": f"/root/{DISCOVERY_TEXT_FILE}",
            "kind": "file",
        },
        {
            "local": str(EVIDENCE_MANIFEST),
            "remote": f"/root/{EVIDENCE_MANIFEST}",
            "kind": "file",
        },
    ]


def build_image() -> Any:
    if modal is None:
        raise RuntimeError("modal is not installed")
    image = attach_current_source_to_existing_image(
        modal.Image.from_id(PINNED_PATH_C_IMAGE_ID)
    )
    image = image.env({"PYTHONPATH": "/root", "ROUTERINTERP_ROOT": "/root"})
    for item in image_contents():
        if item["kind"] == "python":
            continue
        local = Path(item["local"])
        if not local.exists():
            raise PreflightError(f"benchmark image input missing locally: {local}")
        if item["kind"] == "directory":
            image = image.add_local_dir(item["local"], remote_path=item["remote"])
        else:
            image = image.add_local_file(item["local"], remote_path=item["remote"])
    return image


def benchmark_function_kwargs(spec: Any) -> dict[str, Any]:
    """Modal function settings using the supported single-use container option."""
    kwargs = function_kwargs_from_spec(spec)
    kwargs.pop("max_inputs", None)
    if spec.single_use_containers:
        kwargs["single_use_containers"] = True
    return kwargs


def registration_spec() -> dict[str, Any]:
    return {
        "app_name": APP_NAME,
        "function": run_gpu_benchmark_remote.__name__,
        "image": PINNED_PATH_C_IMAGE_ID,
        "resources": {
            "gpu": GPU_TYPE,
            "cpu_cores": 4.0,
            "memory_gib": 48.0,
            "timeout_seconds": GPU_BENCHMARK_TIMEOUT_SECONDS,
            "max_containers": 1,
            "retries": 0,
            "single_use_containers": True,
        },
        "authorization_env": {PAID_EXECUTE_ENV: "1", BENCHMARK_EXECUTE_ENV: "1"},
        "volume": MODAL_VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "image_contents": image_contents(),
        "reservation_usd": GPU_BENCHMARK_CEILING_USD,
    }


def _spawn_registered(payload: dict[str, Any]) -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal is not installed")
    require_benchmark_authorized()
    image = build_image()
    volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
    app = modal.App(name=APP_NAME)
    registered = app.function(
        image=image,
        **benchmark_function_kwargs(GPU_BENCHMARK_SPEC),
        volumes={VOLUME_MOUNT: volume},
        env={
            "ROUTERINTERP_ROOT": "/root",
            "PYTHONPATH": "/root",
            PAID_EXECUTE_ENV: "1",
            BENCHMARK_EXECUTE_ENV: "1",
        },
    )(run_gpu_benchmark_remote)
    from modal_jobs.ipr03_r4_gpu_engineering import (
        close_detached_app_context,
        open_detached_app_context,
    )

    close_detached_app_context()
    volume.hydrate()
    app_id = open_detached_app_context(app)
    from routerinterp.execution.modal_cancel import stop_and_verify_by_app_id

    try:
        call = registered.spawn(payload)
    except BaseException:
        close_detached_app_context()
        stop_and_verify_by_app_id(app_id)
        raise
    function_call_id = str(
        getattr(call, "object_id", None) or getattr(call, "call_id", "") or ""
    )
    if not function_call_id:
        close_detached_app_context()
        stop_and_verify_by_app_id(app_id)
        raise PreflightError("Modal spawn returned no function_call_id")
    return {
        "app_id": app_id,
        "function_call_id": function_call_id,
        "app_name": APP_NAME,
        "output_path": output_path("gpu", str(payload.get("run_id") or "")),
    }


def production_backend() -> ProductionModalBackend:
    return ProductionModalBackend(spawn_fn=_spawn_registered)


def launch_detached_gpu_benchmark(
    payload: dict[str, Any],
    *,
    backend: Any | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    require_benchmark_authorized()
    run_id = str(payload.get("run_id") or "")
    remote = output_path("gpu", run_id)
    chosen = backend if backend is not None else production_backend()
    from modal_jobs.ipr03_r4_gpu_engineering import close_detached_app_context

    try:
        return execute_lifecycle(
            kind="gpu_benchmark",
            payload={
                **payload,
                "output_path": remote,
                "execution_git_sha": payload.get("execution_git_sha")
                or local_execution_git_sha(),
            },
            backend=chosen,
            output_dir=Path(
                output_dir
                or payload.get("lifecycle_dir")
                or f"execution_records/ipr_03_r4_2_c/lifecycle/gpu/{run_id}"
            ),
            remote_volume_path=remote,
            reservation_usd=GPU_BENCHMARK_CEILING_USD,
            run_id=run_id,
            poll_timeout_seconds=GPU_BENCHMARK_TIMEOUT_SECONDS + 300.0,
            require_artifact_seal=True,
            hourly_usd=GPU_HOURLY_USD,
        )
    finally:
        close_detached_app_context()


def launch_command() -> str:
    return (
        "IPR03_R4_PAID_EXECUTE=1 IPR03_R4_BENCHMARK_EXECUTE=1 "
        ".venv/bin/python -c '"
        "from modal_jobs.ipr03_r4_gpu_benchmark import "
        "launch_detached_gpu_benchmark; "
        'print(launch_detached_gpu_benchmark({"run_id": '
        '"IPR-03-R4.2-C-gpu-benchmark-retry"}))\''
    )
