"""Modal app wiring for T011-R2 paired Path-C re-extraction.

This module is the remote entrypoint scaffold. Paid launch remains fail-closed
under T011-R2-A-R1 ($0). Independent session processes and pinned Path-C
identity are enforced by ``execute_modal``.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.execute_modal import (
    build_modal_function_kwargs,
    launch_modal_extraction,
    paid_execution_permitted,
    preflight_modal_extraction,
)
from routerinterp.representations.t011_r2.spec import (
    EXTRACTION_PINS,
    PILOT_PLANNING_CEILING_USD,
    TASK_ID,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = "routerinterp-pytorch-l40s-t011-r2-extraction"
GPU_KWARGS = build_modal_function_kwargs()


def build_app() -> Any:
    if modal is None:
        raise PreflightError("modal SDK is not installed")
    if not paid_execution_permitted():
        raise PreflightError(
            f"{TASK_ID} Modal app build is refused until paid execution is authorized"
        )
    image = modal.Image.from_id(EXTRACTION_PINS["pinned_image_id"])
    app = modal.App(APP_NAME, image=image)
    return app


def remote_preflight(payload: dict[str, Any]) -> dict[str, Any]:
    """Callable by a future authorized launcher."""
    return preflight_modal_extraction(
        projected_usd=payload.get("projected_usd"),
        runtime_identity=payload.get("runtime_identity"),
        git_commit_sha=payload.get("git_commit_sha"),
        working_tree=payload.get("working_tree"),
    )


def refuse_unauthorized_launch(
    projected_usd: float = PILOT_PLANNING_CEILING_USD,
) -> None:
    launch_modal_extraction(projected_usd=projected_usd)
