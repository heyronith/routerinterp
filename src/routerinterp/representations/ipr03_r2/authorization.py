"""Paid-execution gates for IPR-03-R3 (disabled by default).

Task-specific env pins; R1/R2 env cannot authorize R3 workers.
"""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r3.spec import (
    BENCHMARK_EXECUTE_ENV,
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    GPU_ENGINEERING_AUTHORIZED,
    GPU_ENGINEERING_EXECUTE_ENV,
    HARDWARE_BENCHMARK_AUTHORIZED,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
)

# Re-export for launchers / tests
__all__ = [
    "BENCHMARK_EXECUTE_ENV",
    "CPU_ANALYSIS_EXECUTE_ENV",
    "GPU_ENGINEERING_EXECUTE_ENV",
    "PAID_EXECUTE_ENV",
    "benchmark_permitted",
    "cpu_analysis_permitted",
    "gpu_engineering_permitted",
    "refuse_paid_execution",
    "require_cpu_authorized",
    "require_gpu_authorized",
]


def cpu_analysis_permitted() -> bool:
    return (
        PAID_EXECUTION_AUTHORIZED
        and CPU_ANALYSIS_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(CPU_ANALYSIS_EXECUTE_ENV) == "1"
    )


def gpu_engineering_permitted() -> bool:
    return (
        PAID_EXECUTION_AUTHORIZED
        and GPU_ENGINEERING_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(GPU_ENGINEERING_EXECUTE_ENV) == "1"
    )


def benchmark_permitted() -> bool:
    return (
        PAID_EXECUTION_AUTHORIZED
        and HARDWARE_BENCHMARK_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(BENCHMARK_EXECUTE_ENV) == "1"
    )


def refuse_paid_execution() -> dict[str, Any]:
    if cpu_analysis_permitted() or gpu_engineering_permitted() or benchmark_permitted():
        raise PreflightError("IPR-03 paid path unexpectedly permitted")
    return {
        "ok": True,
        "refused": True,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "message": "Paid Modal runs await owner authorization.",
        "task_env": PAID_EXECUTE_ENV,
    }


def require_cpu_authorized() -> None:
    """Launcher check must match worker permission under Modal-set env (B7/AT7a)."""
    if not cpu_analysis_permitted():
        raise PreflightError("IPR-03-R3 CPU analysis launch refused: not authorized")


def require_gpu_authorized() -> None:
    if not gpu_engineering_permitted():
        raise PreflightError("IPR-03-R3 GPU engineering launch refused: not authorized")
