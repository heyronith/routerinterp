"""T011-R1 Modal CPU workers and coordinator. Importing does not launch."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r1.spec import (
    MODAL_COORDINATOR_CPU_CORES,
    MODAL_COORDINATOR_MEMORY_GIB,
    MODAL_COORDINATOR_TIMEOUT_SECONDS,
    MODAL_STARTUP_TIMEOUT_SECONDS,
    MODAL_WORKER_CPU_CORES,
    MODAL_WORKER_MEMORY_GIB,
    MODAL_WORKER_TIMEOUT_SECONDS,
    SELECTED_MODAL_CORES,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]


APP_NAME = "routerinterp-t011-r1-cpu"


def worker_resource_spec(*, max_containers: int = SELECTED_MODAL_CORES) -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=MODAL_WORKER_CPU_CORES,
        memory_gib=MODAL_WORKER_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=MODAL_WORKER_TIMEOUT_SECONDS,
        startup_overhead_seconds=60.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=MODAL_STARTUP_TIMEOUT_SECONDS,
        max_containers=max_containers,
        min_containers=0,
        retries=0,
        network_egress_gib=1.0,
    )


def coordinator_resource_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=MODAL_COORDINATOR_CPU_CORES,
        memory_gib=MODAL_COORDINATOR_MEMORY_GIB,
        gpu=None,
        max_runtime_seconds=MODAL_COORDINATOR_TIMEOUT_SECONDS,
        startup_overhead_seconds=60.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=MODAL_STARTUP_TIMEOUT_SECONDS,
        max_containers=1,
        min_containers=0,
        retries=0,
        network_egress_gib=1.0,
    )


def integration_worker_spec() -> ResourceSpec:
    spec = worker_resource_spec(max_containers=8)
    return ResourceSpec(
        cpu_cores=spec.cpu_cores,
        memory_gib=spec.memory_gib,
        gpu=None,
        max_runtime_seconds=900.0,
        startup_overhead_seconds=spec.startup_overhead_seconds,
        scaledown_window_seconds=spec.scaledown_window_seconds,
        startup_timeout_seconds=spec.startup_timeout_seconds,
        max_containers=8,
        min_containers=0,
        retries=0,
        network_egress_gib=1.0,
    )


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
        .add_local_dir(
            "execution_records/t010_b_r1/artifacts",
            remote_path="/root/execution_records/t010_b_r1/artifacts",
        )
        .add_local_file(
            "execution_records/t011/results.json",
            remote_path="/root/execution_records/t011/results.json",
        )
        .add_local_file(
            "data/prepared/development/records.jsonl",
            remote_path="/root/data/prepared/development/records.jsonl",
        )
        .add_local_file(
            "data/prepared/development/denoising_neutrals.jsonl",
            remote_path="/root/data/prepared/development/denoising_neutrals.jsonl",
        )
        .add_local_file(
            "execution_records/t011_r1/preserved/"
            "desperation_versus_other_affect_iteration_0.json",
            remote_path=(
                "/root/execution_records/t011_r1/preserved/"
                "desperation_versus_other_affect_iteration_0.json"
            ),
        )
    )


if modal is not None:
    app = modal.App(APP_NAME)
    _IMAGE = build_image()
    _WORKER_SPEC = worker_resource_spec()
    _WORKER_KWARGS = function_kwargs_from_spec(_WORKER_SPEC)
    _WORKER_KWARGS["cpu"] = (_WORKER_SPEC.cpu_cores, _WORKER_SPEC.cpu_cores)
    _WORKER_KWARGS["image"] = _IMAGE
    _COORD_SPEC = coordinator_resource_spec()
    _COORD_KWARGS = function_kwargs_from_spec(_COORD_SPEC)
    _COORD_KWARGS["cpu"] = (_COORD_SPEC.cpu_cores, _COORD_SPEC.cpu_cores)
    _COORD_KWARGS["image"] = _IMAGE

    @app.function(**_WORKER_KWARGS)
    def permutation_worker(payload: dict[str, Any]) -> dict[str, Any]:
        from routerinterp.representations.t011.io import refuse_test_path_open
        from routerinterp.representations.t011_r1.equivalence import payload_to_job
        from routerinterp.representations.t011_r1.nested import _permutation_job

        refuse_test_path_open()
        return _permutation_job(payload_to_job(payload))

    @app.function(**_COORD_KWARGS)
    def run_remaining_analysis() -> dict[str, Any]:
        import json
        import shutil
        from pathlib import Path

        from routerinterp.representations.t011.io import (
            load_discovery_dataset,
            refuse_test_path_open,
        )
        from routerinterp.representations.t011_r1.analysis import (
            run_corrected_analysis,
        )
        from routerinterp.representations.t011_r1.checkpoints import (
            sha256_file,
            verify_iteration_checkpoint,
        )
        from routerinterp.representations.t011_r1.equivalence import job_to_payload
        from routerinterp.representations.t011_r1.linear import (
            solver_equivalence_report,
        )
        from routerinterp.representations.t011_r1.spec import (
            PRESERVED_ITERATION0_SHA256,
        )

        refuse_test_path_open()
        solver = solver_equivalence_report()
        if not solver.get("ok"):
            raise RuntimeError("solver equivalence check failed")
        root = Path("/root")
        evidence = root / "execution_records" / "t011_r1"
        preserved = (
            evidence
            / "preserved"
            / "desperation_versus_other_affect_iteration_0.json"
        )
        live = (
            evidence
            / "checkpoints"
            / "desperation_versus_other_affect"
            / "iteration_0.json"
        )
        live.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(preserved, live)
        recovered = verify_iteration_checkpoint(live)
        if recovered["sha256"] != PRESERVED_ITERATION0_SHA256:
            raise RuntimeError("preserved iteration-0 checkpoint hash mismatch")
        if sha256_file(preserved) != PRESERVED_ITERATION0_SHA256:
            raise RuntimeError("durable iteration-0 checkpoint hash mismatch")
        dataset = load_discovery_dataset(root=root)
        original_results = json.loads(
            (root / "execution_records" / "t011" / "results.json").read_text(
                encoding="utf-8"
            )
        )

        def batch_runner(pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
            payloads = [job_to_payload(job) for job in pending]
            rows: list[dict[str, Any]] = []
            for row in permutation_worker.map(payloads, order_outputs=False):
                rows.append(row)
                print(
                    f"T011-R1 Modal permutation {len(rows)}/{len(payloads)}",
                    flush=True,
                )
            return rows

        results, profile = run_corrected_analysis(
            dataset,
            original_results=original_results,
            checkpoint_root=evidence,
            n_workers=128,
            batch_runner=batch_runner,
        )
        checkpoints = {}
        ckpt_root = evidence / "checkpoints"
        for path in sorted(ckpt_root.glob("*/iteration_*.json")):
            checkpoints[path.relative_to(evidence).as_posix()] = {
                "sha256": sha256_file(path),
                "payload": json.loads(path.read_text(encoding="utf-8")),
            }
        return {
            "ok": True,
            "solver": solver,
            "recovered_iteration_0": recovered,
            "dataset": {
                "n_primary": dataset["n_primary"],
                "n_denoising": dataset["n_denoising"],
                "n_topics": dataset["n_topics"],
                "dataset_hashes": dataset["dataset_hashes"],
                "manifest_sha256": dataset["manifest_sha256"],
                "isolation": dataset["isolation"],
            },
            "results": results,
            "profile": profile,
            "checkpoints": checkpoints,
            "test_narratives_accessed": False,
            "gpu_jobs_executed": False,
        }

    app.permutation_worker = permutation_worker  # type: ignore[attr-defined]
    app.run_remaining_analysis = run_remaining_analysis  # type: ignore[attr-defined]
else:  # pragma: no cover
    app = None
    permutation_worker = None
    run_remaining_analysis = None


def build_app(
    *,
    max_containers: int = SELECTED_MODAL_CORES,
    include_discovery: bool = False,
    integration: bool = False,
) -> Any:
    del max_containers, include_discovery
    if modal is None or app is None:
        raise RuntimeError("modal is not installed")
    worker = permutation_worker
    if integration:
        worker = permutation_worker.with_options(timeout=900, max_containers=8)
    app.permutation_worker = worker  # type: ignore[attr-defined]
    return app
