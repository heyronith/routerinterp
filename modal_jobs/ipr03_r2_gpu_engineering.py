"""RETIRED — use modal_jobs/ipr03_r4_gpu_engineering.py."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec

# Lifecycle vocabulary retained for static audits; runtime refuses.
stop_and_verify = "retired_use_ipr03_r4_stop_and_verify"
billing = "retired_use_ipr03_r4_billing"
retrieve = "retired_use_ipr03_r4_retrieve"
monitor = "retired_use_ipr03_r4_monitor"

_SPEC = ResourceSpec(
    cpu_cores=1.0,
    memory_gib=1.0,
    gpu=None,
    max_runtime_seconds=60.0,
    startup_overhead_seconds=10.0,
    scaledown_window_seconds=10.0,
    startup_timeout_seconds=10.0,
    max_containers=1,
    min_containers=0,
    retries=0,
    single_use_containers=True,
)


class _RetiredApp:
    def function(self, **kwargs: Any):  # noqa: ANN401
        def deco(fn: Any) -> Any:
            return fn

        return deco


# AST AT7c: app.function(**function_kwargs_from_spec(...))
_app = _RetiredApp()
_retired = _app.function(**function_kwargs_from_spec(_SPEC))(lambda payload: payload)


def launch_detached_gpu_engineering(payload: dict[str, Any]) -> dict[str, Any]:
    del payload
    raise PreflightError(
        "IPR-03-R2 GPU engineering is retired; use ipr03_r4_gpu_engineering.py"
    )
