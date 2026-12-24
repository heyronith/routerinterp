"""Modal GPU entry for the IPR-03-A exploratory pilot. Paid execution refused."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.authorization import (
    refuse_paid_execution,
    require_paid_authorized,
)
from routerinterp.representations.ipr03_a.spec import (
    GPU_APP_NAME,
    PAID_EXECUTION_AUTHORIZED,
    PINNED_PATH_C_IMAGE_ID,
)
from routerinterp.representations.ipr03_a.worker import run_path_c_worker

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = GPU_APP_NAME


def gpu_pilot_worker(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("sealed_test"):
        raise PreflightError("exploratory pilot refuses sealed-test access")
    require_paid_authorized()
    return run_path_c_worker(payload, require_paid_authorization=True)


def launch_detached_gpu_pilot(payload: dict[str, Any]) -> dict[str, Any]:
    del payload
    if not PAID_EXECUTION_AUTHORIZED:
        refuse_paid_execution()
    raise PreflightError("IPR-03-A paid execution is not authorized")


def packaged_image_id() -> str:
    return PINNED_PATH_C_IMAGE_ID
