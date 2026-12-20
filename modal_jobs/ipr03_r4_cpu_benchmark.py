"""Target-hardware CPU benchmark registration and detached launch.

The default launch uses ProductionModalBackend with the registered spawn
function. Paid execution remains disabled until benchmark authorization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.ipr03_r2.authorization import (
    BENCHMARK_EXECUTE_ENV,
    PAID_EXECUTE_ENV,
    require_benchmark_authorized,
)
from routerinterp.representations.ipr03_r3.spec import REQUIRED_CONTRASTS
from routerinterp.representations.ipr03_r4.benchmark import (
    CPU_BENCHMARK_CEILING_USD,
    CPU_BENCHMARK_TIMEOUT_SECONDS,
    CPU_CORES,
    CPU_HOURLY_USD,
    CPU_MEMORY_GIB,
    DISCOVERY_EVIDENCE,
    DISCOVERY_TEXT_FILE,
    EVIDENCE_MANIFEST,
    ROUTING_MANIFEST,
    VOLUME_MOUNT,
    benchmark_cpu_workload,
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
    CPU_BENCHMARK_APP_NAME,
    MODAL_VOLUME_NAME,
    TASK_ID,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = CPU_BENCHMARK_APP_NAME
BENCHMARK_CONTRASTS = tuple(REQUIRED_CONTRASTS[:1])
BENCHMARK_ITERATIONS = (0,)
BENCHMARK_BOOTSTRAP = 32
BENCHMARK_PERMUTATIONS = 2

CPU_BENCHMARK_SPEC = ResourceSpec(
    cpu_cores=CPU_CORES,
    memory_gib=CPU_MEMORY_GIB,
    gpu=None,
    max_runtime_seconds=CPU_BENCHMARK_TIMEOUT_SECONDS,
    startup_overhead_seconds=300.0,
    scaledown_window_seconds=10.0,
    startup_timeout_seconds=300.0,
    max_containers=1,
    min_containers=0,
    retries=0,
    network_egress_gib=1.0,
    storage_gib_months=1.0,
    single_use_containers=True,
)


def run_cpu_benchmark_remote(payload: dict[str, Any]) -> dict[str, Any]:
    require_benchmark_authorized()
    try:
        return _run_cpu_benchmark(payload)
    except Exception as exc:
        run_id = str(payload.get("run_id") or "")
        if run_id:
            persist_benchmark_failure(kind="cpu", run_id=run_id, exc=exc)
        raise


def _run_cpu_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    run_id = str(payload.get("run_id") or "")
    remote = output_path("cpu", run_id)
    inventory = verify_runtime_inventory("cpu")
    measured = benchmark_cpu_workload(
        n_bootstrap=int(payload.get("n_bootstrap") or BENCHMARK_BOOTSTRAP),
        n_permutations=int(payload.get("n_permutations") or BENCHMARK_PERMUTATIONS),
        contrasts=BENCHMARK_CONTRASTS,
        iterations=BENCHMARK_ITERATIONS,
    )
    result = {
        **measured,
        "task": TASK_ID,
        "benchmark_task": "IPR-03-R4.2",
        "app_name": APP_NAME,
        "run_id": run_id,
        "output_path": remote,
        "execution_git_sha": payload.get("execution_git_sha"),
        "memory_consumption": memory_consumption(),
        "env": BENCHMARK_EXECUTE_ENV,
    }
    persisted = persist_benchmark_output(
        kind="cpu",
        run_id=run_id,
        result=result,
        inventory=inventory,
    )
    return {**result, "persisted": persisted, "status": "completed"}


def image_contents() -> list[dict[str, str]]:
    return [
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
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5", "scikit-learn==1.6.1")
        .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
        .env({"PYTHONPATH": "/root/src:/root", "ROUTERINTERP_ROOT": "/root"})
    )
    for item in image_contents():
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
        "function": run_cpu_benchmark_remote.__name__,
        "image": "debian_slim_python_3.12",
        "dependencies": ["numpy==2.5.5", "scikit-learn==1.6.1", "torch==2.6.0"],
        "resources": {
            "cpu_cores": CPU_CORES,
            "memory_gib": CPU_MEMORY_GIB,
            "timeout_seconds": CPU_BENCHMARK_TIMEOUT_SECONDS,
            "max_containers": 1,
            "retries": 0,
            "single_use_containers": True,
        },
        "authorization_env": {PAID_EXECUTE_ENV: "1", BENCHMARK_EXECUTE_ENV: "1"},
        "volume": MODAL_VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "image_contents": image_contents(),
        "reservation_usd": CPU_BENCHMARK_CEILING_USD,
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
        **benchmark_function_kwargs(CPU_BENCHMARK_SPEC),
        volumes={VOLUME_MOUNT: volume},
        env={
            "ROUTERINTERP_ROOT": "/root",
            "PYTHONPATH": "/root/src:/root",
            PAID_EXECUTE_ENV: "1",
            BENCHMARK_EXECUTE_ENV: "1",
        },
    )(run_cpu_benchmark_remote)
    from modal_jobs.ipr03_r4_cpu_analysis import (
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
        "output_path": output_path("cpu", str(payload.get("run_id") or "")),
    }


def production_backend() -> ProductionModalBackend:
    return ProductionModalBackend(spawn_fn=_spawn_registered)


def launch_detached_cpu_benchmark(
    payload: dict[str, Any],
    *,
    backend: Any | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    require_benchmark_authorized()
    run_id = str(payload.get("run_id") or "")
    remote = output_path("cpu", run_id)
    chosen = backend if backend is not None else production_backend()
    from modal_jobs.ipr03_r4_cpu_analysis import close_detached_app_context

    try:
        return execute_lifecycle(
            kind="cpu_benchmark",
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
                or f"execution_records/ipr_03_r4_2/lifecycle/cpu/{run_id}"
            ),
            remote_volume_path=remote,
            reservation_usd=CPU_BENCHMARK_CEILING_USD,
            run_id=run_id,
            poll_timeout_seconds=CPU_BENCHMARK_TIMEOUT_SECONDS + 300.0,
            require_artifact_seal=True,
            hourly_usd=CPU_HOURLY_USD,
        )
    finally:
        close_detached_app_context()


def benchmark_nested_analysis(
    *,
    n_records: int = 840,
    dim: int = 1536,
    n_permutations: int = 2,
    n_bootstrap: int = 32,
) -> dict[str, Any]:
    """Run authenticated nested contrast computation at dimension 1536.

    The production benchmark requires all 840 discovery records. A smaller
    authenticated prefix is accepted only to exercise the same computation
    in local acceptance tests.
    """
    if dim != 1536:
        raise PreflightError("CPU benchmark uses discovery dimension 1536")
    if n_records == 840:
        out = benchmark_cpu_workload(
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            contrasts=("desperation_versus_other_affect",),
            iterations=(0,),
            parallel_workers=(1,),
        )
        unit = out["parallel_throughput"][0]
        out["measured_seconds_per_nested_unit"] = unit["wall_seconds"]
        return out
    if not 8 <= n_records < 840:
        raise PreflightError("nested benchmark subset must contain 8 to 839 records")

    import time

    import numpy as np

    from routerinterp.representations.ipr03_r2.nine_contrast import (
        contrast_mask,
        run_single_contrast,
    )
    from routerinterp.representations.ipr03_r4.benchmark import (
        load_authenticated_discovery,
    )

    data = load_authenticated_discovery()
    contrast = "desperation_versus_other_affect"
    include, _labels = contrast_mask(data["records"], contrast)
    by_category: dict[str, list[int]] = {}
    for i in np.where(include)[0]:
        by_category.setdefault(
            str(data["records"][i]["research_category"]), []
        ).append(int(i))
    if not by_category:
        raise PreflightError("authenticated contrast has no included records")
    per_category = max(1, n_records // len(by_category))
    chosen_list: list[int] = []
    for category in sorted(by_category):
        chosen_list.extend(by_category[category][:per_category])
    remaining = [
        i
        for category in sorted(by_category)
        for i in by_category[category][per_category:]
    ]
    chosen_list.extend(remaining[: max(0, n_records - len(chosen_list))])
    chosen = np.sort(np.asarray(chosen_list[:n_records], dtype=int))
    if chosen.size < 8:
        raise PreflightError("authenticated contrast subset is too small")
    features = data["features_by_iter"][0][chosen]
    started = time.perf_counter()
    result = run_single_contrast(
        contrast=contrast,
        features=features,
        records=[data["records"][i] for i in chosen],
        texts=[data["texts"][i] for i in chosen],
        topics=[data["topics"][i] for i in chosen],
        lengths=data["lengths"][chosen],
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
    )
    elapsed = time.perf_counter() - started
    return {
        "ok": bool(result.get("ok")),
        "workload": "nested_contrast_analysis",
        "input_source": "authenticated_committed_discovery",
        "dim": int(features.shape[1]),
        "n_records": int(features.shape[0]),
        "measured_seconds_per_nested_unit": elapsed,
        "parallel_throughput": [{"workers": 1, "wall_seconds": elapsed}],
        "includes": [
            "nested_logistic",
            "tfidf",
            "bag_of_words",
            "residualized_direction",
            "paired_bootstrap",
            "permutations",
            "length_sensitivity",
        ],
        "residualized_direction_present": "residualized_direction" in result,
    }


def launch_command() -> str:
    return (
        "IPR03_R4_PAID_EXECUTE=1 IPR03_R4_BENCHMARK_EXECUTE=1 "
        ".venv/bin/python -c '"
        "from modal_jobs.ipr03_r4_cpu_benchmark import "
        "launch_detached_cpu_benchmark; "
        'print(launch_detached_cpu_benchmark({"run_id": '
        '"IPR-03-R4.2-cpu-benchmark"}))\''
    )
