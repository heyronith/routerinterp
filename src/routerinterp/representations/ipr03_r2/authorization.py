"""Paid-execution gates for IPR-03-R2 (disabled by default)."""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.spec import (
    BENCHMARK_EXECUTE_ENV,
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    GPU_ENGINEERING_AUTHORIZED,
    GPU_ENGINEERING_EXECUTE_ENV,
    HARDWARE_BENCHMARK_AUTHORIZED,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
)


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
        raise PreflightError("IPR-03-R2 paid path unexpectedly permitted")
    return {
        "ok": True,
        "refused": True,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "cpu_analysis_authorized": CPU_ANALYSIS_AUTHORIZED,
        "gpu_engineering_authorized": GPU_ENGINEERING_AUTHORIZED,
        "hardware_benchmark_authorized": HARDWARE_BENCHMARK_AUTHORIZED,
        "message": (
            "IPR-03-R2 production implementation ready; Modal CPU/GPU/benchmark "
            "runs await owner authorization. Stop before paid execution."
        ),
    }


def _r1_cpu_authorized() -> bool:
    from routerinterp.representations.ipr03_r1 import spec as r1

    return bool(r1.PAID_EXECUTION_AUTHORIZED and r1.CPU_ANALYSIS_AUTHORIZED)


def _r1_gpu_authorized() -> bool:
    from routerinterp.representations.ipr03_r1 import spec as r1

    return bool(r1.PAID_EXECUTION_AUTHORIZED and r1.GPU_ENGINEERING_AUTHORIZED)


def require_cpu_authorized() -> None:
    if (PAID_EXECUTION_AUTHORIZED and CPU_ANALYSIS_AUTHORIZED) or _r1_cpu_authorized():
        return
    raise PreflightError("IPR-03-R2 CPU analysis launch refused: not authorized")


def require_gpu_authorized() -> None:
    if (PAID_EXECUTION_AUTHORIZED and GPU_ENGINEERING_AUTHORIZED) or (
        _r1_gpu_authorized()
    ):
        return
    raise PreflightError("IPR-03-R2 GPU engineering launch refused: not authorized")
