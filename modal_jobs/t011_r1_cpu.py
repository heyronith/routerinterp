"""T011-R1 Modal CPU workers and detached coordinator with Volume checkpoints."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r1.spec import (
    MODAL_COORDINATOR_CPU_CORES,
    MODAL_COORDINATOR_MEMORY_GIB,
    MODAL_COORDINATOR_TIMEOUT_SECONDS,
    MODAL_STARTUP_TIMEOUT_SECONDS,
    MODAL_VOLUME_MOUNT,
    MODAL_VOLUME_NAME,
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
        storage_gib_months=20.0,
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
    )


if modal is not None:
    app = modal.App(APP_NAME)
    _IMAGE = build_image()
    _VOLUME = modal.Volume.from_name(
        MODAL_VOLUME_NAME,
        create_if_missing=True,
        version=2,
    )
    _VOLUMES = {MODAL_VOLUME_MOUNT: _VOLUME}
    _WORKER_SPEC = worker_resource_spec()
    _WORKER_KWARGS = function_kwargs_from_spec(_WORKER_SPEC)
    _WORKER_KWARGS["cpu"] = (_WORKER_SPEC.cpu_cores, _WORKER_SPEC.cpu_cores)
    _WORKER_KWARGS["image"] = _IMAGE
    _WORKER_KWARGS["volumes"] = _VOLUMES
    _COORD_SPEC = coordinator_resource_spec()
    _COORD_KWARGS = function_kwargs_from_spec(_COORD_SPEC)
    _COORD_KWARGS["cpu"] = (_COORD_SPEC.cpu_cores, _COORD_SPEC.cpu_cores)
    _COORD_KWARGS["image"] = _IMAGE
    _COORD_KWARGS["volumes"] = _VOLUMES

    @app.function(**_WORKER_KWARGS)
    def permutation_worker(payload: dict[str, Any]) -> dict[str, Any]:
        from routerinterp.representations.t011.io import refuse_test_path_open
        from routerinterp.representations.t011_r1.equivalence import payload_to_job
        from routerinterp.representations.t011_r1.nested import _permutation_job

        refuse_test_path_open()
        return _permutation_job(payload_to_job(payload))

    @app.function(**_COORD_KWARGS)
    def run_remaining_analysis(
        already_spent_usd: float = 0.0,
        ceiling_usd: float = 30.0,
    ) -> dict[str, Any]:
        import json
        from pathlib import Path

        from routerinterp.representations.t011.io import (
            load_discovery_dataset,
            refuse_test_path_open,
        )
        from routerinterp.representations.t011_r1.analysis import (
            run_corrected_analysis,
        )
        from routerinterp.representations.t011_r1.checkpoints import sha256_file
        from routerinterp.representations.t011_r1.equivalence import job_to_payload
        from routerinterp.representations.t011_r1.linear import (
            solver_equivalence_report,
        )
        from routerinterp.representations.t011_r1.safeguards import (
            CloudSafeguards,
            SafeguardConfig,
            SafeguardStop,
        )
        from routerinterp.representations.t011_r1.spec import (
            MODAL_PLANNING_CEILING_USD,
            SELECTED_MODAL_CORES,
        )
        from routerinterp.representations.t011_r1.volume_store import (
            inventory_iteration_checkpoints,
            inventory_permutation_progress,
            register_commit_hook,
            volume_artifacts_dir,
            volume_checkpoint_root,
            write_status,
        )

        refuse_test_path_open()
        volume = _VOLUME
        volume.reload()
        register_commit_hook(volume.commit)

        evidence = volume_checkpoint_root(MODAL_VOLUME_MOUNT)
        evidence.mkdir(parents=True, exist_ok=True)
        recovered = inventory_iteration_checkpoints(evidence)
        if len(recovered) < 16:
            raise RuntimeError(
                "expected >=16 recovered iteration checkpoints on Volume, "
                f"got {len(recovered)}"
            )
        perm_progress = inventory_permutation_progress(evidence)
        write_status(
            evidence,
            {
                "stage": "coordinator_start",
                "recovered_iteration_checkpoints": {
                    key: value["sha256"] for key, value in recovered.items()
                },
                "permutation_progress": perm_progress,
                "already_spent_usd": float(already_spent_usd),
                "ceiling_usd": float(ceiling_usd),
            },
        )

        solver = solver_equivalence_report()
        if not solver.get("ok"):
            raise RuntimeError("solver equivalence check failed")

        # Cumulative planning ceiling; historical spend is never re-accrued.
        safeguards = CloudSafeguards(
            evidence,
            SafeguardConfig(
                ceiling_usd=float(ceiling_usd or MODAL_PLANNING_CEILING_USD),
                already_spent_usd=float(already_spent_usd),
            ),
        )

        def safeguard_check(stage: str) -> None:
            safeguards.check(stage=stage)

        dataset = load_discovery_dataset(root=Path("/root"))
        original_results = json.loads(
            (Path("/root") / "execution_records" / "t011" / "results.json").read_text(
                encoding="utf-8"
            )
        )

        def batch_runner(pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
            payloads = [job_to_payload(job) for job in pending]
            n_workers = float(min(len(payloads), SELECTED_MODAL_CORES))
            # Use a dotted stage name so check() recognizes the worker wave.
            safeguards.begin_phase(
                "coordinator.permutation_map",
                n_workers=n_workers,
            )
            safeguards.check(stage="coordinator.permutation_map")
            rows: list[dict[str, Any]] = []
            try:
                for row in permutation_worker.map(payloads, order_outputs=False):
                    rows.append(row)
                    print(
                        f"T011-R1 Modal permutation {len(rows)}/{len(payloads)}",
                        flush=True,
                    )
            finally:
                safeguards.begin_phase("serial", n_workers=0.0)
            volume.commit()
            return rows

        try:
            results, profile = run_corrected_analysis(
                dataset,
                original_results=original_results,
                checkpoint_root=evidence,
                n_workers=128,
                batch_runner=batch_runner,
                safeguard_check=safeguard_check,
            )
        except SafeguardStop as exc:
            write_status(
                evidence,
                {
                    "stage": "safeguard_stop",
                    "detail": str(exc),
                    "projected_spent_usd": safeguards.projected_spent(),
                },
            )
            volume.commit()
            return {
                "ok": False,
                "safeguard_stop": True,
                "detail": str(exc),
                "recovered_iteration_checkpoints": {
                    key: value["sha256"] for key, value in recovered.items()
                },
                "test_narratives_accessed": False,
                "gpu_jobs_executed": False,
            }

        artifacts = volume_artifacts_dir(evidence)
        artifacts.mkdir(parents=True, exist_ok=True)
        (artifacts / "results.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (artifacts / "runtime_profile.json").write_text(
            json.dumps(profile, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (artifacts / "solver_equivalence.json").write_text(
            json.dumps(solver, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        final_checkpoints = inventory_iteration_checkpoints(evidence)
        checkpoint_payloads = {}
        for rel, meta in final_checkpoints.items():
            path = evidence / rel
            checkpoint_payloads[rel] = {
                "sha256": meta["sha256"],
                "payload": json.loads(path.read_text(encoding="utf-8")),
            }
        write_status(
            evidence,
            {
                "stage": "complete",
                "projected_spent_usd": safeguards.projected_spent(),
                "n_iteration_checkpoints": len(final_checkpoints),
            },
        )
        volume.commit()
        return {
            "ok": True,
            "solver": solver,
            "recovered_iteration_checkpoints": {
                key: value["sha256"] for key, value in recovered.items()
            },
            "final_iteration_checkpoints": {
                key: value["sha256"] for key, value in final_checkpoints.items()
            },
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
            "checkpoints": checkpoint_payloads,
            "artifact_hashes": {
                "artifacts/results.json": sha256_file(artifacts / "results.json"),
                "artifacts/runtime_profile.json": sha256_file(
                    artifacts / "runtime_profile.json"
                ),
            },
            "projected_spent_usd": safeguards.projected_spent(),
            "volume_name": MODAL_VOLUME_NAME,
            "volume_mount": MODAL_VOLUME_MOUNT,
            "test_narratives_accessed": False,
            "gpu_jobs_executed": False,
        }

    @app.function(
        image=_IMAGE,
        cpu=(1.0, 1.0),
        memory=2048,
        timeout=300,
        volumes=_VOLUMES,
    )
    def detach_survival_probe(token: str) -> dict[str, Any]:
        """Bounded integration probe: write Volume marker and survive detach."""
        import json
        import time
        from pathlib import Path

        volume = _VOLUME
        volume.reload()
        root = Path(MODAL_VOLUME_MOUNT) / "integration"
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "detach_probe.json"
        marker.write_text(
            json.dumps(
                {"token": token, "wrote": True, "sleep_seconds": 45},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        volume.commit()
        time.sleep(45)
        volume.reload()
        return {
            "ok": True,
            "token": token,
            "marker": marker.as_posix(),
            "marker_exists": marker.is_file(),
        }

    app.permutation_worker = permutation_worker  # type: ignore[attr-defined]
    app.run_remaining_analysis = run_remaining_analysis  # type: ignore[attr-defined]
    app.detach_survival_probe = detach_survival_probe  # type: ignore[attr-defined]
else:  # pragma: no cover
    app = None
    permutation_worker = None
    run_remaining_analysis = None
    detach_survival_probe = None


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
