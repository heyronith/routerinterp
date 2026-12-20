"""IPR-03-R1 Modal GPU launcher — delegates to R2 genuine worker when authorized."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.spec import (
    GPU_ENGINEERING_AUTHORIZED,
    TASK_ID,
)

APP_NAME = "routerinterp-ipr03-r1-gpu-engineering"


def launch_detached_gpu_engineering(payload: dict[str, Any]) -> dict[str, Any]:
    if not GPU_ENGINEERING_AUTHORIZED:
        raise PreflightError(
            "IPR-03-R1 GPU engineering launch refused: not authorized (prep only)"
        )
    from modal_jobs.ipr03_r2_gpu_engineering import (
        launch_detached_gpu_engineering as _launch,
    )

    return _launch({**payload, "delegated_from": TASK_ID, "not_t013_science": True})
