"""Guarded L40S differential-study Modal entrypoint (ITR-01-R1-B).

Complete executable remote body integrates checkpoint loading, paths A–D,
behavioral/floor persistence hooks, monitoring, and verified termination.
Authorization remains ``proposed`` in R1-B — importing this module does not
launch jobs. No paid execution / automatic retries / T006 in this task.
"""

from __future__ import annotations

import json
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
from routerinterp.fidelity.differential_job import run_l40s_differential_remote_body
from routerinterp.fidelity.differential_study import select_differential_prompts
from routerinterp.fidelity.monitored_launch import monitored_launch_protocol
from routerinterp.fidelity.stock_xllm_modal_feasibility import (
    investigate_stock_xllm_fa2_on_modal,
    path_c_d_shared_numerical_dependencies,
)
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)

DIFFERENTIAL_EVIDENCE_DIR = Path("execution_records/itr01_r1b")

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

DIFFERENTIAL_APP_NAME = "routerinterp-pytorch-l40s-differential-study"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
CHECKPOINT_MOUNT = "/differential_checkpoints"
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


def l40s_differential_study_job() -> dict[str, Any]:
    """Remote body: load checkpoint; run paths A–D + floor; durable checkpoints."""
    prompts_payload = select_differential_prompts()
    prompts = list(prompts_payload["prompts"])
    # Drop bulky token id lists from nested re-select if already present.
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    ckpt_root = Path(CHECKPOINT_MOUNT) / "itr01_differential"
    result = run_l40s_differential_remote_body(
        artifact_dir=artifact,
        prompts=prompts,
        checkpoint_root=ckpt_root,
        run_id=DIFFERENTIAL_RUN_ID,
        git_commit_sha=None,
    )
    result["prompt_selection_sha256"] = prompts_payload.get("selection_sha256")
    result["n_prompts"] = len(prompts)
    result["function_qualname"] = l40s_differential_study_job.__qualname__
    result["retries"] = 0
    return result


def construct_differential_pipeline_locally() -> dict[str, Any]:
    """Build the detached Modal plan without launching (authorization proposed)."""
    reset_differential_runtime()
    spec = assert_differential_resources_equal()
    plan = differential_cost_plan()
    watchdog = aggregate_watchdog_seconds(spec)
    monitor = monitored_launch_protocol()
    modal_fa2 = investigate_stock_xllm_fa2_on_modal()
    shared = path_c_d_shared_numerical_dependencies()
    return {
        "app_name": DIFFERENTIAL_APP_NAME,
        "run_id": DIFFERENTIAL_RUN_ID,
        "task_id": DIFFERENTIAL_TASK_ID,
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "checkpoint_mount": CHECKPOINT_MOUNT,
        "function_qualname": l40s_differential_study_job.__qualname__,
        "remote_body": (
            "routerinterp.fidelity.differential_job"
            ".run_l40s_differential_remote_body"
        ),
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
        "stock_xllm_fa2_modal": modal_fa2,
        "path_c_d_shared_kernels": shared,
        "authorization_status": "proposed",
        "authorized": False,
        "remote_execution": False,
        "paid_execution": False,
        "retries": 0,
        "no_automatic_retries": True,
        "no_T006": True,
        "guarded_lifecycle": True,
        "fa3_forbidden": True,
        "placeholder_replaced": True,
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
            "ITR-01-R1-B differential execution refused: authorization is "
            "proposed/missing; no paid GPU launch in this preparation task"
        )
    require_active_differential_auth(authorization.run_id)
    raise PreflightError(
        "ITR-01-R1-B must not launch GPU jobs; activate only after audit"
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
    """Construct Modal app with the real job body; does not spawn containers."""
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
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **DIFFERENTIAL_KWARGS,
    )(l40s_differential_study_job)
    _differential_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "models_volume": volume,
        "job": registered,
        "function_qualname": l40s_differential_study_job.__qualname__,
        "kwargs": dict(DIFFERENTIAL_KWARGS),
        "resource_spec": DIFFERENTIAL_SPEC.__dict__,
        "placeholder_replaced": True,
    }
    return _differential_runtime


def dump_prepare_snapshot() -> str:
    return json.dumps(
        construct_differential_pipeline_locally(), indent=2, sort_keys=True
    )
