"""Guarded L40S behavioral-fidelity pilot Modal entrypoint (T005-S2-D-R1).

Reuses the existing PyTorch image and ``routerinterp-models`` checkpoint volume.
Importing this module does not launch jobs. ``execute_l40s_behavioral_pilot``
follows the S2-C guarded lifecycle and refuses while authorization is
``proposed``. Remote body wires real HellaSwag + paired ARC-Easy evaluators,
H1/H2@4 cache checks, and recurrent-core reference routing.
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
    assert_checkpoint_acquired,
)
from routerinterp.execution.s0_records import (
    promote_execution_record,
    write_runtime_record,
)
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.fidelity.calibration_runtime import (
    ATTACHED_SOURCE_MODULES,
    attach_current_source_to_existing_image,
    verify_local_imports,
    write_json,
)
from routerinterp.fidelity.pilot_data import (
    PILOT_DATA_REMOTE_DIR,
    attach_pilot_data_to_image,
    default_staging_dir,
    stage_pilot_selection_files,
)
from routerinterp.fidelity.pilot_job import accept_pilot_remote_result
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.pilot_estimate import (
    PILOT_RUN_ID,
    PILOT_TASK_ID,
    PINNED_IMAGE_ID,
    l40s_pilot_spec,
    pilot_cost_plan,
)

PILOT_EVIDENCE_DIR = Path("execution_records/t005s2e")

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

PILOT_APP_NAME = "routerinterp-pytorch-l40s-behavioral-pilot"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

PILOT_SPEC = l40s_pilot_spec()
PILOT_KWARGS = function_kwargs_from_spec(PILOT_SPEC)

_pilot_runtime: dict[str, Any] | None = None


def reset_pilot_runtime() -> None:
    global _pilot_runtime
    _pilot_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _stop_fn(app: Any | None, *, app_id: str | None = None) -> dict[str, Any]:
    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(detail="pilot stop_fn before app_id capture")
    assert app_id is not None
    if app is None:
        return stop_and_verify_by_app_id(str(app_id))
    return stop_and_verify_app(app, app_id=str(app_id))


def _failure_payload(
    *,
    operation: str,
    authorization: Authorization | None,
    git_sha: str | None,
    app_holder: dict[str, Any],
    watchdog: AggregateWatchdog | None,
    error: BaseException,
) -> dict[str, Any]:
    stop_result = getattr(watchdog, "stop_result", None) if watchdog else None
    app_id = app_holder.get("app_id")
    if not app_id:
        app_obj = app_holder.get("app")
        captured = getattr(app_obj, "app_id", None) if app_obj is not None else None
        if captured:
            app_id = str(captured)
    return {
        "status": "failed",
        "operation": operation,
        "run_id": authorization.run_id if authorization else None,
        "git_commit_sha": git_sha,
        "workspace_id": WORKSPACE_ID,
        "app_id": app_id,
        "error_type": type(error).__name__,
        "error": str(error),
        "watchdog_stages": list(watchdog.stages) if watchdog else [],
        "cancellation_evidence": stop_result,
    }


def _pilot_evidence_dir(root: Path | None = None) -> Path:
    path = (root or repo_root()) / PILOT_EVIDENCE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _persist_failure_and_cancel(
    name: str,
    payload: dict[str, Any],
    *,
    root: Path | None = None,
) -> Path:
    write_runtime_record(name, payload)
    promoted = promote_execution_record(name, payload)
    evidence = _pilot_evidence_dir(root)
    cancel = payload.get("cancellation_evidence")
    write_json(
        evidence / "failure.json",
        {
            "status": "failed",
            "reason": str(
                payload.get("error_type") or payload.get("status") or "failed"
            ),
            "detail": {
                "operation": payload.get("operation"),
                "error": payload.get("error"),
                "git_commit_sha": payload.get("git_commit_sha"),
                "promoted_record": str(promoted),
            },
            "app_id": payload.get("app_id"),
            "cancellation_evidence": cancel,
            "task_id": PILOT_TASK_ID,
            "run_id": PILOT_RUN_ID,
            "authorization_status": "proposed",
            "paid_execution": False,
        },
    )
    if isinstance(cancel, dict):
        write_json(
            evidence / "cancellation.json",
            {
                "status": "cancelled",
                "reason": "watchdog_or_failure_stop",
                "detail": {"operation": payload.get("operation")},
                "app_id": payload.get("app_id"),
                "stop_result": cancel,
                "task_id": PILOT_TASK_ID,
                "run_id": PILOT_RUN_ID,
                "authorization_status": "proposed",
                "paid_execution": False,
            },
        )
    return promoted


def assert_pilot_resources_equal() -> ResourceSpec:
    if function_kwargs_from_spec(PILOT_SPEC) != PILOT_KWARGS:
        raise PreflightError("pilot function kwargs drifted from PILOT_SPEC")
    matches = [
        r
        for r in load_approvals()
        if r.task_id == PILOT_TASK_ID and r.run_id == PILOT_RUN_ID
    ]
    if len(matches) != 1:
        raise PreflightError(f"expected one pilot approval; found {len(matches)}")
    envelope = matches[0].resource_envelope()
    if envelope != PILOT_SPEC:
        raise PreflightError(
            f"approval envelope != application resources: "
            f"{envelope!r} vs {PILOT_SPEC!r}"
        )
    return PILOT_SPEC


def l40s_behavioral_pilot_job() -> dict[str, Any]:
    """Remote body: checkpoint load + H1/H2@4 + HS/ARC N=100 from attached data."""
    import torch

    from routerinterp.fidelity.pilot_data import load_attached_pilot_examples
    from routerinterp.fidelity.pilot_job import run_pilot_job_core
    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.pilot_estimate import PINNED_IMAGE_ID as _IMG
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.runtime.load import load_huginn_from_artifact
    from routerinterp.runtime.tokenizer import load_checkpoint_tokenizer

    imports = verify_local_imports()
    if not imports["ok"]:
        return {
            "status": "failed",
            "reason": "remote_import_unavailable",
            "import_report": imports,
        }

    device = torch.device("cuda")
    dtype = torch.bfloat16
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    pins = load_huginn_pins()
    verify_local_checkpoint(artifact, pins)
    model, meta = load_huginn_from_artifact(artifact, device=device, dtype=dtype)
    tokenizer = load_checkpoint_tokenizer(artifact)
    # Attached normalized selections only — no remote parquet / Hub download.
    hs_ex, arc_ex, dataset_meta = load_attached_pilot_examples(PILOT_DATA_REMOTE_DIR)
    result = run_pilot_job_core(
        model,
        tokenizer=tokenizer,
        hellaswag_examples=hs_ex,
        arc_easy_examples=arc_ex,
        device=device,
        require_cuda_l40s=True,
        load_meta=meta if isinstance(meta, dict) else {"meta": meta},
        dataset_meta=dataset_meta,
    )
    result["image_id_expected"] = _IMG
    result["artifact_dir"] = str(artifact)
    result["pilot_data_remote_dir"] = PILOT_DATA_REMOTE_DIR
    result["no_remote_parquet_download"] = True
    return result


def get_pilot_runtime(
    *,
    image_id: str | None = PINNED_IMAGE_ID,
    staging_dir: Path | str | None = None,
) -> dict[str, Any]:
    global _pilot_runtime
    if _pilot_runtime is not None:
        return _pilot_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    assert_pilot_resources_equal()
    staged = stage_pilot_selection_files(
        dest=Path(staging_dir) if staging_dir else default_staging_dir()
    )
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    image = attach_pilot_data_to_image(image, staged["staging_dir"])
    app = modal.App(name=PILOT_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **PILOT_KWARGS,
    )(l40s_behavioral_pilot_job)
    _pilot_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "source_attach": list(ATTACHED_SOURCE_MODULES),
        "pilot_data_attach": {
            "remote_dir": PILOT_DATA_REMOTE_DIR,
            "staging_dir": staged["staging_dir"],
            "manifest_sha256": staged["manifest_sha256"],
            "no_remote_parquet_download": True,
        },
        "rebuild_dependencies": False,
        "models_volume": volume,
        "l40s_behavioral_pilot_job": registered,
        "function_qualname": l40s_behavioral_pilot_job.__qualname__,
        "kwargs": dict(PILOT_KWARGS),
        "resource_spec": PILOT_SPEC.__dict__,
    }
    return _pilot_runtime


def require_active_pilot_auth(run_id: str = PILOT_RUN_ID) -> None:
    records = load_approvals()
    matches = [r for r in records if r.task_id == PILOT_TASK_ID and r.run_id == run_id]
    if matches and not is_activatable(matches[0]):
        raise PreflightError(
            f"Pilot authorization {run_id!r} is not active "
            f"(status={matches[0].status!r}); do not launch until activated "
            "after independent launch audit and explicit user approval"
        )
    lookup_approval(PILOT_TASK_ID, run_id, records=records)


def construct_pilot_pipeline_locally() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    reset_pilot_runtime()
    spec = assert_pilot_resources_equal()
    plan = pilot_cost_plan()
    from routerinterp.execution.campaign_monitor import default_operation_limits

    limits = default_operation_limits()
    watchdog = aggregate_watchdog_seconds(spec)
    return {
        "app_name": PILOT_APP_NAME,
        "run_id": PILOT_RUN_ID,
        "task_id": PILOT_TASK_ID,
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "function_qualname": l40s_behavioral_pilot_job.__qualname__,
        "kwargs": dict(PILOT_KWARGS),
        "resource_spec": spec.__dict__,
        "resource_equality_enforced": True,
        "cost_plan": plan,
        "within_ceiling": plan["within_ceiling"],
        "aggregate_watchdog_seconds": watchdog,
        "monitor_deadlines": {
            "hellaswag_n100": limits.get("hellaswag_n100"),
            "arc_easy_n100": limits.get("arc_easy_n100"),
            "behavioral_pilot": limits.get("behavioral_pilot"),
            "aligned_with_aggregate_watchdog": (
                abs(float(limits.get("behavioral_pilot", -1)) - watchdog) < 1e-9
            ),
        },
        "authorized": True,
        "status": "active",
        "remote_execution": False,
        "rebuild_dependencies": False,
        "diagnostic_pilot_only": True,
        "no_full_benchmark_sweeps": True,
        "no_T006": True,
        "guarded_lifecycle": True,
        "acceptance_rejects_missing_benchmarks": True,
        "attached_pilot_data": True,
        "no_remote_parquet_download": True,
    }


def consume_pilot_authorization(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> tuple[ResourceSpec, float]:
    """Consume the pilot row only (independent of T005-S0 campaign)."""
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    require_active_pilot_auth(authorization.run_id)
    live_ws = assert_live_workspace()
    _ = live_ws
    spec = requested_spec or PILOT_SPEC
    assert_pilot_resources_equal()
    if spec != PILOT_SPEC:
        raise PreflightError(
            f"requested_spec {spec!r} != authorized PILOT_SPEC {PILOT_SPEC!r}"
        )
    if authorization.task_id != PILOT_TASK_ID:
        raise PreflightError(f"task_id {authorization.task_id!r} != {PILOT_TASK_ID}")
    if authorization.run_id != PILOT_RUN_ID:
        raise PreflightError(f"run_id {authorization.run_id!r} != {PILOT_RUN_ID}")
    path = ledger_path()
    with exclusive_ledger(path):
        ledger = Ledger.load(path)
        estimate = validate_preflight(
            authorization,
            spec,
            application_spec=spec,
            ledger=ledger,
        )
        record = lookup_approval(authorization.task_id, authorization.run_id)
        amount = float(estimate.total_usd)
        if amount > float(record.max_budget_usd) + 1e-9:
            raise PreflightError(
                f"estimated ${amount:.6f} exceeds pilot ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        ledger.consume(record, amount)
    return spec, amount


def execute_l40s_behavioral_pilot(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Guarded pilot launch — blocked while authorization is proposed."""
    require_active_pilot_auth(authorization.run_id)
    assert_checkpoint_acquired()
    assert_pilot_resources_equal()

    git_sha = _git_sha()
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(PILOT_SPEC),
        stop_fn=lambda: _stop_fn(app_holder["app"], app_id=app_holder.get("app_id")),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        write_runtime_record(
            "t005s2d_behavioral_pilot_inflight.json",
            {
                "status": "inflight",
                "operation": "behavioral_pilot",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
            },
        )
        spec, estimated = consume_pilot_authorization(
            authorization, requested_spec=requested_spec
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_pilot_runtime()
        app = runtime["app"]
        app_holder["app"] = app
        volume = runtime["models_volume"]
        volume.hydrate()
        volume.info()
        watchdog.mark_stage("volumes_hydrated")
        watchdog.raise_if_failed()
        with app.run():
            captured_id = getattr(app, "app_id", None)
            if captured_id:
                app_holder["app_id"] = str(captured_id)
                write_runtime_record(
                    "t005s2d_behavioral_pilot_inflight.json",
                    {
                        "status": "inflight",
                        "operation": "behavioral_pilot",
                        "run_id": authorization.run_id,
                        "git_commit_sha": git_sha,
                        "workspace_id": WORKSPACE_ID,
                        "app_id": app_holder.get("app_id"),
                    },
                )
            watchdog.mark_stage("app_started", detail=str(app_holder.get("app_id")))
            watchdog.raise_if_failed()
            remote_result = runtime["l40s_behavioral_pilot_job"].remote()
            accept_pilot_remote_result(remote_result)
            watchdog.mark_stage("remote_complete")
            payload = {
                "status": "ok",
                "operation": "behavioral_pilot",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "estimated_cost_usd": estimated,
                "workspace_id": WORKSPACE_ID,
                "app_id": app_holder.get("app_id"),
                "image_id": runtime.get("image_id"),
                "source_attach": runtime.get("source_attach"),
                "rebuild_dependencies": False,
                "resource_equality_enforced": True,
                "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
                "watchdog_stages": list(watchdog.stages),
                "result": remote_result,
                "diagnostic_pilot_only": True,
                "not_full_benchmark_equivalence": True,
            }
            promote_execution_record("t005s2d_behavioral_pilot_result.json", payload)
            return payload
    except BaseException as exc:
        _persist_failure_and_cancel(
            "t005s2d_behavioral_pilot_failure.json",
            _failure_payload(
                operation="behavioral_pilot",
                authorization=authorization,
                git_sha=git_sha,
                app_holder=app_holder,
                watchdog=watchdog,
                error=exc,
            ),
        )
        raise
    finally:
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()
