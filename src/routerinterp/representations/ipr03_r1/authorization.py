"""Paid-execution refusal for IPR-03-R1 prep."""

from __future__ import annotations

import os
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.spec import (
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    GPU_ENGINEERING_AUTHORIZED,
    GPU_ENGINEERING_EXECUTE_ENV,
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


def refuse_paid_execution() -> dict[str, Any]:
    if cpu_analysis_permitted() or gpu_engineering_permitted():
        raise PreflightError("IPR-03-R1 paid path unexpectedly permitted")
    return {
        "ok": True,
        "refused": True,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "cpu_analysis_authorized": CPU_ANALYSIS_AUTHORIZED,
        "gpu_engineering_authorized": GPU_ENGINEERING_AUTHORIZED,
        "message": (
            "IPR-03-R1 preparation complete; intensive Modal CPU/GPU runs "
            "await owner authorization. Stop before paid execution."
        ),
    }
