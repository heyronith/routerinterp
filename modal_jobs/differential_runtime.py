"""Guarded L40S differential-study Modal entrypoint (ITR-01-R1-A).

Detached execution with authorization guards, durable checkpoints, campaign
monitor heartbeats, and verified termination. Authorization remains
``proposed`` — importing or constructing this module does not launch jobs.
No GPU execution in ITR-01-R1-A. No automatic retries. No T006.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import (
    is_activatable,
    load_approvals,
    lookup_approval,
)
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    function_kwargs_from_spec,
)
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.modal_cancel import (
    is_modal_app_id,
    pre_app_id_timeout_result,
    stop_and_verify_app,
    stop_and_verify_by_app_id,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.s0_lifecycle import (
    REQUIRED_WORKSPACE_ID,
    aggregate_watchdog_seconds,
)
from routerinterp.fidelity.calibration_runtime import (
    ATTACHED_SOURCE_MODULES,
    attach_current_source_to_existing_image,
    write_json,
)
from routerinterp.fidelity.differential_estimate import (
    DIFFERENTIAL_RUN_ID,
    DIFFERENTIAL_TASK_ID,
    PINNED_IMAGE_ID,
    differential_cost_plan,
    l40s_differential_spec,
)
from routerinterp.fidelity.monitored_launch import monitored_launch_protocol
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)

DIFFERENTIAL_EVIDENCE_DIR = Path("execution_records/itr01_r1a")

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

DIFFERENTIAL_APP_NAME = "routerinterp-pytorch-l40s-differential-study"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

DIFFERENTIAL_SPEC = l40s_differential_spec()
DIFFERENTIAL_KWARGS = function_kwargs_from_spec(DIFFERENTIAL_SPEC)

_differential_runtime: dict[str, Any] | None = None


def reset_differential_runtime() -> None:
    global _differential_runtime
    _differential_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _stop_fn(app: Any | None, *, app_id: str | None = None) -> dict[str, Any]:
    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(
            detail="differential stop_fn before app_id capture"
        )
    assert app_id is not None
    if app is None:
        return stop_and_verify_by_app_id(str(app_id))
    return stop_and_verify_app(app, app_id=str(app_id))


def assert_differential_resources_equal() -> ResourceSpec:
    if function_kwargs_from_spec(DIFFERENTIAL_SPEC) != DIFFERENTIAL_KWARGS:
        raise PreflightError(
            "differential function kwargs drifted from DIFFERENTIAL_SPEC"
        )
    return DIFFERENTIAL_SPEC


def require_active_differential_auth(run_id: str = DIFFERENTIAL_RUN_ID) -> None:
    records = load_approvals()
    matches = [
        r
        for r in records
        if r.task_id == DIFFERENTIAL_TASK_ID and r.run_id == run_id
    ]
    if not matches:
        raise PreflightError(
            f"No differential authorization for {DIFFERENTIAL_TASK_ID}/{run_id}; "
            "status remains proposed until independent launch audit + user approval"
        )
    if not is_activatable(matches[0]):
        raise PreflightError(
            f"Differential authorization {run_id!r} is not active "
            f"(status={matches[0].status!r}); do not launch until activated "
            "after independent launch audit and explicit user approval"
        )
    lookup_approval(DIFFERENTIAL_TASK_ID, run_id, records=records)


def construct_differential_pipeline_locally() -> dict[str, Any]:
    """Build the detached Modal plan without launching (authorization proposed)."""
    reset_differential_runtime()
    spec = assert_differential_resources_equal()
    plan = differential_cost_plan()
    watchdog = aggregate_watchdog_seconds(spec)
    monitor = monitored_launch_protocol()
    return {
        "app_name": DIFFERENTIAL_APP_NAME,
        "run_id": DIFFERENTIAL_RUN_ID,
        "task_id": DIFFERENTIAL_TASK_ID,
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "kwargs": dict(DIFFERENTIAL_KWARGS),
        "resource_spec": spec.__dict__,
        "resource_equality_enforced": True,
        "cost_plan": plan,
        "within_ceiling": plan["within_ceiling"],
        "aggregate_watchdog_seconds": watchdog,
        "monitor_protocol": monitor,
        "requires_detached_monitor_heartbeats": True,
        "requires_verified_termination": True,
        "durable_checkpoints": True,
        "checkpoint_resume_by_key": True,
        "authorization_status": "proposed",
        "authorized": False,
        "remote_execution": False,
        "paid_execution": False,
        "retries": 0,
        "no_automatic_retries": True,
        "no_T006": True,
        "guarded_lifecycle": True,
        "fa3_forbidden": True,
        "source_attach_modules": list(ATTACHED_SOURCE_MODULES),
        "modal_sdk_available": modal is not None,
        "ok": True,
    }


def execute_l40s_differential_study(
    authorization: Authorization | None = None,
) -> dict[str, Any]:
    """Refuse while authorization is proposed / missing (fail-closed)."""
    if authorization is None:
        raise PreflightError(
            "ITR-01-R1-A differential execution refused: authorization is "
            "proposed/missing; no GPU launch in readiness task"
        )
    require_active_differential_auth(authorization.run_id)
    raise PreflightError(
        "ITR-01-R1-A must not launch GPU jobs; activate only after audit"
    )


def write_differential_modal_prepare_artifact(
    *,
    root: Path | None = None,
) -> Path:
    out_dir = (root or repo_root()) / DIFFERENTIAL_EVIDENCE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = construct_differential_pipeline_locally()
    path = out_dir / "modal_detached_prepare.json"
    write_json(path, payload)
    return path


def get_differential_runtime(
    *,
    image_id: str | None = PINNED_IMAGE_ID,
) -> dict[str, Any]:
    """Construct Modal app objects locally; does not spawn containers."""
    global _differential_runtime
    if _differential_runtime is not None:
        return _differential_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    assert_differential_resources_equal()
    require_active_differential_auth()  # fails while proposed / missing
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    app = modal.App(name=DIFFERENTIAL_APP_NAME)

    def _placeholder_job() -> dict[str, Any]:
        return {"status": "not_implemented_in_r1a_prepare"}

    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **DIFFERENTIAL_KWARGS,
    )(_placeholder_job)
    _differential_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "models_volume": volume,
        "job": registered,
        "kwargs": dict(DIFFERENTIAL_KWARGS),
        "resource_spec": DIFFERENTIAL_SPEC.__dict__,
    }
    return _differential_runtime
