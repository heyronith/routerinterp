"""Minimal Modal app definition.

Importing this module does not run jobs, deploy apps, or create volumes.
Do not execute `modal run` or `modal deploy` for T003.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import (
    Authorization,
    ResourceSpec,
    guarded_remote,
    load_compute_config,
)

APP_NAME = "routerinterp"
PINNED_MODAL_SDK = "1.7.0"

# Explicit resource limits applied to the inert smoke-test function.
# GPU is omitted: CPU-only unless a later authorized task enables L4.
FUNCTION_KWARGS: dict[str, Any] = {
    "cpu": 1.0,
    "memory": 2048,  # MiB; 2 GiB
    "timeout": 300,
    "startup_timeout": 120,
    "retries": 0,
    "max_containers": 1,
    "min_containers": 0,
    "scaledown_window": 10,
}

try:
    import modal
except ImportError:  # pragma: no cover - CI still installs modal via [dev]
    modal = None  # type: ignore[assignment]
    app = None
    smoke_test = None
else:
    image = modal.Image.debian_slim(python_version="3.12")
    app = modal.App(name=APP_NAME, image=image)

    @app.function(**FUNCTION_KWARGS)
    def smoke_test() -> dict[str, str]:
        """Inert function. Must not be invoked remotely during T003."""
        return {"status": "ok", "note": "inert smoke test; no model load"}


def resource_spec_from_app() -> ResourceSpec:
    cfg = load_compute_config()
    limits = cfg["limits"]
    return ResourceSpec(
        cpu_cores=float(FUNCTION_KWARGS["cpu"]),
        memory_gib=float(FUNCTION_KWARGS["memory"]) / 1024.0,
        gpu=None,
        max_runtime_seconds=float(FUNCTION_KWARGS["timeout"]),
        startup_overhead_seconds=float(limits["startup_overhead_seconds"]),
        scaledown_window_seconds=float(FUNCTION_KWARGS["scaledown_window"]),
        storage_gib_months=0.0,
        max_containers=int(FUNCTION_KWARGS["max_containers"]),
        min_containers=int(FUNCTION_KWARGS["min_containers"]),
        retries=int(FUNCTION_KWARGS["retries"]),
    )


def submit_smoke_test(authorization: Authorization) -> Any:
    """Project-controlled remote entrypoint. Preflight runs first."""
    if smoke_test is None:
        raise RuntimeError("modal SDK is not installed")
    return guarded_remote(smoke_test.remote, authorization, resource_spec_from_app())
