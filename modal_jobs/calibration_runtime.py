"""Guarded L40S calibration-only Modal entrypoint (T005-S2-B-R2).

Reuses the existing PyTorch image id and ``routerinterp-models`` checkpoint
volume. Attaches current source modules via ``add_local_python_source`` without
rebuilding pip/CUDA layers. Importing this module does not download weights or
launch jobs. ``execute_l40s_calibration`` refuses to run while the authorization
is ``proposed`` (status must be ``active`` after independent audit + user approval).

R2 corrections:
- Unpack ``(model, meta)`` from ``load_huginn_from_artifact``.
- Attach current source to ``Image.from_id`` (no dependency rebuild).
- Enforce authorized == application resource equality.
- Persist failure and cancellation evidence.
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
    assert_authorized_equals_application,
    attach_current_source_to_existing_image,
    loader_contract,
    persist_cancellation_evidence,
    persist_failure_evidence,
    remote_import_check_plan,
    verify_local_imports,
)
from routerinterp.models.calib_estimate import (
    CALIBRATION_RUN_ID,
    CALIBRATION_TASK_ID,
    PINNED_EXISTING_IMAGE_ID,
    calibration_cost_plan,
    l40s_calibration_spec,
)
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

CALIB_APP_NAME = "routerinterp-pytorch-l40s-calibration"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

CALIB_SPEC = l40s_calibration_spec()
CALIB_KWARGS = function_kwargs_from_spec(CALIB_SPEC)

_calib_runtime: dict[str, Any] | None = None


def reset_calibration_runtime() -> None:
    global _calib_runtime
    _calib_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _stop_fn(app: Any | None, *, app_id: str | None = None) -> dict[str, Any]:
    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(
            detail="calibration stop_fn before app_id capture"
        )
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


def _persist_failure_and_cancel(
    name: str,
    payload: dict[str, Any],
    *,
    root: Path | None = None,
) -> Path:
    """Persist failure + optional cancellation evidence (runtime + R2 evidence)."""
    write_runtime_record(name, payload)
    promoted = promote_execution_record(name, payload)
    cancel = payload.get("cancellation_evidence")
    persist_failure_evidence(
        reason=str(payload.get("error_type") or payload.get("status") or "failed"),
        detail={
            "operation": payload.get("operation"),
            "error": payload.get("error"),
            "git_commit_sha": payload.get("git_commit_sha"),
            "promoted_record": str(promoted),
        },
        root=root,
        app_id=(
            payload.get("app_id") if isinstance(payload.get("app_id"), str) else None
        ),
        cancellation_evidence=cancel if isinstance(cancel, dict) else None,
    )
    if isinstance(cancel, dict):
        persist_cancellation_evidence(
            reason="watchdog_or_failure_stop",
            detail={"operation": payload.get("operation")},
            root=root,
            app_id=payload.get("app_id")
            if isinstance(payload.get("app_id"), str)
            else None,
            stop_result=cancel,
        )
    return promoted


def l40s_calibration_job() -> dict[str, Any]:
    """Remote body: load pretrained Huginn from volume; measure calib matrix.

    Critical R2 fix: unpack ``(model, meta)`` via ``execute_calibration_job_core``.
    """
    import torch

    from routerinterp.fidelity.calibration_runtime import execute_calibration_job_core
    from routerinterp.fidelity.functional_reference import (
        numerical_reference_limitations,
    )
    from routerinterp.fidelity.throughput import SEQUENCE_LENGTHS
    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.pins import load_huginn_pins

    # Verify attached source is importable inside the container.
    import_report = verify_local_imports()
    if not import_report["ok"]:
        return {
            "status": "failed",
            "reason": "remote_import_unavailable",
            "import_report": import_report,
            "rebuild_dependencies": False,
            "paid_execution": False,
            "numerical_reference_limitations": numerical_reference_limitations(),
            "claims_pretrained_fidelity": False,
        }

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for L40S calibration")
    device_name = torch.cuda.get_device_name(0)
    if "L40S" not in device_name.upper():
        raise RuntimeError(f"required L40S; found {device_name!r}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required on L40S calibration path")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    pins = load_huginn_pins()
    verify_local_checkpoint(artifact, pins)

    body = execute_calibration_job_core(
        artifact,
        device=device,
        dtype=dtype,
        model_source=f"pretrained:{pins.hub_id}@{pins.hub_revision}",
        sequence_lengths=SEQUENCE_LENGTHS,
        repeats=3,
        warmup=1,
    )
    return {
        **body,
        "device_name": device_name,
        "dtype": str(dtype),
        "image_id_expected": PINNED_EXISTING_IMAGE_ID,
        "artifact_dir": str(artifact),
        "import_report": import_report,
        "source_attach": list(ATTACHED_SOURCE_MODULES),
        "rebuild_dependencies": False,
        "resource_equality_enforced": True,
        "benchmark_sweeps": False,
        "checkpoint_redownload": False,
    }


def get_calibration_runtime(
    *,
    image_id: str | None = PINNED_EXISTING_IMAGE_ID,
) -> dict[str, Any]:
    """Construct Modal App/Function reusing the existing image + models volume.

    Attaches current source modules without rebuilding dependencies.
    """
    global _calib_runtime
    if _calib_runtime is not None:
        return _calib_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    assert_authorized_equals_application(application_kwargs=CALIB_KWARGS)
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        # Fallback path only — readiness prefers the pinned existing image id.
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    app = modal.App(name=CALIB_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **CALIB_KWARGS,
    )(l40s_calibration_job)
    _calib_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "source_attach": list(ATTACHED_SOURCE_MODULES),
        "rebuild_dependencies": False,
        "models_volume": volume,
        "l40s_calibration_job": registered,
        "function_qualname": l40s_calibration_job.__qualname__,
        "kind": "pytorch_l40s_calibration",
        "kwargs": dict(CALIB_KWARGS),
        "resource_spec": CALIB_SPEC.__dict__,
        "resource_equality_enforced": True,
    }
    return _calib_runtime


def require_active_calibration_auth(run_id: str = CALIBRATION_RUN_ID) -> None:
    records = load_approvals()
    matches = [
        r for r in records if r.task_id == CALIBRATION_TASK_ID and r.run_id == run_id
    ]
    if matches and not is_activatable(matches[0]):
        raise PreflightError(
            f"Calibration authorization {run_id!r} is not active "
            f"(status={matches[0].status!r}); do not launch until activated "
            "after independent audit and explicit user approval"
        )
    lookup_approval(CALIBRATION_TASK_ID, run_id, records=records)


def construct_calibration_pipeline_locally() -> dict[str, Any]:
    """Construct Modal objects without remote contact (prepare-only)."""
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    reset_calibration_runtime()
    spec = assert_authorized_equals_application(application_kwargs=CALIB_KWARGS)
    plan = calibration_cost_plan()
    imports = verify_local_imports()
    return {
        "app_name": CALIB_APP_NAME,
        "run_id": CALIBRATION_RUN_ID,
        "task_id": CALIBRATION_TASK_ID,
        "existing_image_id": PINNED_EXISTING_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "function_qualname": l40s_calibration_job.__qualname__,
        "kwargs": dict(CALIB_KWARGS),
        "resource_spec": spec.__dict__,
        "resource_equality_enforced": True,
        "authorized_equals_application": True,
        "image_attach": remote_import_check_plan(),
        "local_import_check": imports,
        "loader_contract": loader_contract(),
        "cost_plan": plan,
        "within_ceiling": plan["within_ceiling"],
        "authorized": True,
        "status": "active",
        "remote_execution": False,
        "custom_cuda": False,
        "benchmark_sweeps": False,
        "checkpoint_redownload": False,
        "rebuild_dependencies": False,
    }


def consume_calibration_authorization(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> tuple[ResourceSpec, float]:
    """Consume the calibration row only (independent of T005-S0 campaign)."""
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    require_active_calibration_auth(authorization.run_id)
    live_ws = assert_live_workspace()
    _ = live_ws
    spec = requested_spec or CALIB_SPEC
    assert_authorized_equals_application(application_kwargs=CALIB_KWARGS)
    if spec != CALIB_SPEC:
        raise PreflightError(
            f"requested_spec {spec!r} != authorized CALIB_SPEC {CALIB_SPEC!r}"
        )
    if authorization.task_id != CALIBRATION_TASK_ID:
        raise PreflightError(
            f"task_id {authorization.task_id!r} != {CALIBRATION_TASK_ID}"
        )
    if authorization.run_id != CALIBRATION_RUN_ID:
        raise PreflightError(f"run_id {authorization.run_id!r} != {CALIBRATION_RUN_ID}")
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
                f"estimated ${amount:.6f} exceeds calibration ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        ledger.consume(record, amount)
    return spec, amount


def execute_l40s_calibration(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Guarded calibration launch — blocked while authorization is proposed."""
    require_active_calibration_auth(authorization.run_id)
    assert_checkpoint_acquired()
    assert_authorized_equals_application(application_kwargs=CALIB_KWARGS)

    git_sha = _git_sha()
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(CALIB_SPEC),
        stop_fn=lambda: _stop_fn(app_holder["app"], app_id=app_holder.get("app_id")),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        write_runtime_record(
            "t005s2c_throughput_calibration_inflight.json",
            {
                "status": "inflight",
                "operation": "throughput_calibration",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
            },
        )
        spec, estimated = consume_calibration_authorization(
            authorization, requested_spec=requested_spec
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_calibration_runtime()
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
                    "t005s2c_throughput_calibration_inflight.json",
                    {
                        "status": "inflight",
                        "operation": "throughput_calibration",
                        "run_id": authorization.run_id,
                        "git_commit_sha": git_sha,
                        "workspace_id": WORKSPACE_ID,
                        "app_id": app_holder.get("app_id"),
                    },
                )
            watchdog.mark_stage("app_started", detail=str(app_holder.get("app_id")))
            watchdog.raise_if_failed()
            remote_result = runtime["l40s_calibration_job"].remote()
            # Failed remote checks must propagate as execution failures.
            if (
                not isinstance(remote_result, dict)
                or remote_result.get("status") != "ok"
            ):
                raise RuntimeError(f"remote calibration job failed: {remote_result!r}")
            if remote_result.get("routing_equivalence", {}).get("ok") is not True:
                raise RuntimeError(
                    "remote routing equivalence check failed: "
                    f"{remote_result.get('routing_equivalence')!r}"
                )
            thr = remote_result.get("throughput") or {}
            if not thr.get("executed") or not thr.get("cells"):
                raise RuntimeError(f"remote throughput matrix incomplete: {thr!r}")
            watchdog.mark_stage("remote_complete")
            payload = {
                "status": "ok",
                "operation": "throughput_calibration",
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
            }
            promote_execution_record(
                "t005s2c_throughput_calibration_result.json", payload
            )
            return payload
    except BaseException as exc:
        _persist_failure_and_cancel(
            "t005s2c_throughput_calibration_failure.json",
            _failure_payload(
                operation="throughput_calibration",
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
