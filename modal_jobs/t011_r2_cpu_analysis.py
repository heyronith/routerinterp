"""T011-R2 Modal CPU analysis app (executable path; launch gated by auth).

Reuses T011-R1 CPU Modal image/volume patterns and T011-R2 volume naming.
The remote entrypoint runs integrity → analyze → seal. Paid/detached launch
remains refused until ``CPU_ANALYSIS_AUTHORIZED`` after research-lead verification.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import function_kwargs_from_spec
from routerinterp.representations.t011_r2.cpu_analysis_prep import (
    analysis_cpu_resource_spec,
)
from routerinterp.representations.t011_r2.spec import (
    ANALYSIS_CPU_APP_NAME,
    ANALYSIS_CPU_WATCHDOG_SECONDS,
    AUTH_PROPAGATION_ENV,
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    EVIDENCE_DIRNAME,
    GPU_EXECUTION_AUTHORIZED,
    HISTORICAL_ACTIVATIONS_IMAGE_RELPATH,
    MODELS_VOLUME_NAME,
    PAIRED_EXTRACTION_DIRNAME,
    PARENT_EVIDENCE_DIRNAME,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import VOLUME_MOUNT

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]


APP_NAME = ANALYSIS_CPU_APP_NAME
CPU_SPEC = analysis_cpu_resource_spec()
CPU_KWARGS = function_kwargs_from_spec(CPU_SPEC)


def build_image() -> Any:
    if modal is None:
        raise RuntimeError("modal is not installed")
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5")
        # CPU torch only — required because routerinterp.representations package init
        # imports fidelity/torch paths even for numpy activation analysis.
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
            HISTORICAL_ACTIVATIONS_IMAGE_RELPATH,
            remote_path=f"/root/{HISTORICAL_ACTIVATIONS_IMAGE_RELPATH}",
        )
        .add_local_file(
            f"execution_records/{PARENT_EVIDENCE_DIRNAME}/directions.json",
            remote_path=(
                f"/root/execution_records/{PARENT_EVIDENCE_DIRNAME}/directions.json"
            ),
        )
        .add_local_dir(
            f"execution_records/{EVIDENCE_DIRNAME}/{PAIRED_EXTRACTION_DIRNAME}",
            remote_path=(
                f"/root/execution_records/{EVIDENCE_DIRNAME}/{PAIRED_EXTRACTION_DIRNAME}"
            ),
        )
        .add_local_file(
            f"execution_records/{EVIDENCE_DIRNAME}/sample_pilot.json",
            remote_path=(
                f"/root/execution_records/{EVIDENCE_DIRNAME}/sample_pilot.json"
            ),
        )
        .add_local_file(
            "tests/fixtures/t011_r2_pilot_discovery_rows.json",
            remote_path="/root/tests/fixtures/t011_r2_pilot_discovery_rows.json",
        )
    )


def build_app() -> Any:
    """Return the module-level Modal app (functions registered at import)."""
    if modal is None:
        raise RuntimeError("modal is not installed")
    if GPU_EXECUTION_AUTHORIZED:
        raise RuntimeError(
            "CPU analysis app refuses build while GPU_EXECUTION_AUTHORIZED is True"
        )
    return app


if modal is not None:
    app = modal.App(APP_NAME)
    _IMAGE = build_image()
    _VOLUME = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=False)
    _FUNCTION_KWARGS = {
        "image": _IMAGE,
        "volumes": {VOLUME_MOUNT: _VOLUME},
        "timeout": int(CPU_SPEC.max_runtime_seconds),
        "cpu": CPU_SPEC.cpu_cores,
        "memory": int(CPU_SPEC.memory_gib * 1024),
        "retries": 0,
        # Do not inject AUTH_PROPAGATION_ENV. Empty string is not unset and
        # would fail verify_worker_authorization before payload binding.
        "env": {
            CPU_ANALYSIS_EXECUTE_ENV: "1",
            "ROUTERINTERP_REQUIRE_REMOTE_LAYOUT": "1",
            "ROUTERINTERP_ROOT": "/root",
        },
    }

    @app.function(**_FUNCTION_KWARGS)
    def analyze_preserved_activations(payload: dict[str, Any]) -> dict[str, Any]:
        """Remote CPU analysis: integrity, genuine analyze, dual-SHA, seal."""
        from routerinterp.representations.t011_r2.execute_cpu_analysis import (
            run_remote_cpu_analysis_body,
        )

        if not payload.get("allow_synthetic_fixture") and not CPU_ANALYSIS_AUTHORIZED:
            raise RuntimeError(
                f"{TASK_ID} refuses remote analyze while "
                "CPU_ANALYSIS_AUTHORIZED=False "
                f"(watchdog_seconds={ANALYSIS_CPU_WATCHDOG_SECONDS})"
            )
        _VOLUME.reload()
        result = run_remote_cpu_analysis_body(payload)
        _VOLUME.commit()
        return result
else:  # pragma: no cover
    app = None  # type: ignore[assignment]
    analyze_preserved_activations = None  # type: ignore[assignment]


def preparation_summary() -> dict[str, Any]:
    return {
        "app_name": APP_NAME,
        "task": TASK_ID,
        "gpu": None,
        "cpu_cores": CPU_SPEC.cpu_cores,
        "memory_gib": CPU_SPEC.memory_gib,
        "max_runtime_seconds": CPU_SPEC.max_runtime_seconds,
        "watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
        "volume": MODELS_VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "cpu_analysis_authorized": bool(CPU_ANALYSIS_AUTHORIZED),
        "paid_execution_authorized": bool(CPU_ANALYSIS_AUTHORIZED),
        "entrypoint": "analyze_preserved_activations",
        "entrypoint_executable": True,
        "launch_refused_until_authorized": not CPU_ANALYSIS_AUTHORIZED,
        "historical_activations_packaged": HISTORICAL_ACTIVATIONS_IMAGE_RELPATH,
        "worker_env_keys": [
            CPU_ANALYSIS_EXECUTE_ENV,
            "ROUTERINTERP_REQUIRE_REMOTE_LAYOUT",
            "ROUTERINTERP_ROOT",
        ],
        "auth_propagation_env": AUTH_PROPAGATION_ENV,
        "auth_propagation_injected_at_build": False,
        "auth_propagation_bound_by_worker": True,
    }
