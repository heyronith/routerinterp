"""Modal GPU engineering validation for P2-F1/P2-F2 (gated; not T013 science)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.spec import (
    ENVELOPE_GPU_ENGINEERING_USD,
    GPU_ENGINEERING_AUTHORIZED,
    TASK_ID,
)

APP_NAME = "routerinterp-ipr03-r1-gpu-engineering"


def launch_detached_gpu_engineering(payload: dict[str, Any]) -> dict[str, Any]:
    if not GPU_ENGINEERING_AUTHORIZED:
        raise PreflightError(
            "IPR-03-R1 GPU engineering launch refused: not authorized (prep only)"
        )
    raise PreflightError(
        f"{TASK_ID} GPU engineering not enabled in this preparation commit; "
        f"envelope ${ENVELOPE_GPU_ENGINEERING_USD:.2f} awaits owner authorization; "
        "not T013 scientific execution"
    )
