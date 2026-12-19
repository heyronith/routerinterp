"""T011-R2 Modal CPU analysis app skeleton (preparation only; no paid launch).

Reuses T011-R1 CPU Modal patterns and T011-R2 volume naming. Paid analyze is
refused until explicitly authorized after research-lead approval.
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
    GPU_EXECUTION_AUTHORIZED,
    MODELS_VOLUME_NAME,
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
        .add_local_file("pyproject.toml", remote_path="/root/pyproject.toml")
    )


def build_app() -> Any:
    if modal is None:
        raise RuntimeError("modal is not installed")
    if GPU_EXECUTION_AUTHORIZED:
        raise RuntimeError(
            "CPU analysis app refuses build while GPU_EXECUTION_AUTHORIZED is True"
        )
    volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=False)
    image = build_image()
    app = modal.App(APP_NAME)

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        timeout=int(CPU_SPEC.max_runtime_seconds),
        cpu=CPU_SPEC.cpu_cores,
        memory=int(CPU_SPEC.memory_gib * 1024),
        retries=0,
    )
    def analyze_preserved_activations(payload: dict[str, Any]) -> dict[str, Any]:
        """Placeholder remote entrypoint — not invoked under T011-R2-D $0 prep."""
        raise RuntimeError(
            f"{TASK_ID} refuses paid/remote analyze during preparation-only phase; "
            f"watchdog_seconds={ANALYSIS_CPU_WATCHDOG_SECONDS}"
        )

    return app


def preparation_summary() -> dict[str, Any]:
    return {
        "app_name": APP_NAME,
        "task": TASK_ID,
        "gpu": None,
        "resource_kwargs": {
            k: CPU_KWARGS.get(k)
            for k in ("cpu", "memory", "timeout", "retries", "max_containers")
            if k in CPU_KWARGS or True
        },
        "cpu_cores": CPU_SPEC.cpu_cores,
        "memory_gib": CPU_SPEC.memory_gib,
        "max_runtime_seconds": CPU_SPEC.max_runtime_seconds,
        "watchdog_seconds": ANALYSIS_CPU_WATCHDOG_SECONDS,
        "volume": MODELS_VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "paid_execution_authorized": False,
        "entrypoint_refuses_until_authorized": True,
    }
