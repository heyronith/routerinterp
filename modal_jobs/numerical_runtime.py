"""Guarded L40S numerical-fidelity Modal entrypoint (T005-S2-G).

Reuses the existing PyTorch image and ``routerinterp-models`` checkpoint volume.
Mirrors the S2-E/S2-C guarded lifecycle with detached campaign-monitor
heartbeats and verified termination. ``execute_l40s_numerical_fidelity``
refuses while authorization is ``proposed``. Importing this module does not
launch jobs.
"""

from __future__ import annotations

import os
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
from routerinterp.fidelity.monitored_launch import (
    start_numerical_monitor,
    stop_numerical_monitor,
    verify_termination_evidence,
    wait_for_monitor_heartbeats,
)
from routerinterp.fidelity.numerical_job import accept_numerical_remote_result
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.numerical_estimate import (
    NUMERICAL_RUN_ID,
    NUMERICAL_TASK_ID,
    PINNED_IMAGE_ID,
    l40s_numerical_spec,
    numerical_cost_plan,
)

NUMERICAL_EVIDENCE_DIR = Path("execution_records/t005s2g")

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

NUMERICAL_APP_NAME = "routerinterp-pytorch-l40s-numerical-fidelity"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

NUMERICAL_SPEC = l40s_numerical_spec()
NUMERICAL_KWARGS = function_kwargs_from_spec(NUMERICAL_SPEC)

_numerical_runtime: dict[str, Any] | None = None


def reset_numerical_runtime() -> None:
    global _numerical_runtime
    _numerical_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _stop_fn(app: Any | None, *, app_id: str | None = None) -> dict[str, Any]:
    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(
            detail="numerical stop_fn before app_id capture"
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


def _numerical_evidence_dir(root: Path | None = None) -> Path:
    path = (root or repo_root()) / NUMERICAL_EVIDENCE_DIR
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
    evidence = _numerical_evidence_dir(root)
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
            "task_id": NUMERICAL_TASK_ID,
            "run_id": NUMERICAL_RUN_ID,
            "authorization_status": "proposed",
            "paid_execution": False,
        },
    )
    return promoted


def assert_numerical_resources_equal() -> ResourceSpec:
    if function_kwargs_from_spec(NUMERICAL_SPEC) != NUMERICAL_KWARGS:
        raise PreflightError("numerical function kwargs drifted from NUMERICAL_SPEC")
    matches = [
        r
        for r in load_approvals()
        if r.task_id == NUMERICAL_TASK_ID and r.run_id == NUMERICAL_RUN_ID
    ]
    if len(matches) != 1:
        raise PreflightError(f"expected one numerical approval; found {len(matches)}")
    envelope = matches[0].resource_envelope()
    if envelope != NUMERICAL_SPEC:
        raise PreflightError(
            f"approval envelope != application resources: "
            f"{envelope!r} vs {NUMERICAL_SPEC!r}"
        )
    return NUMERICAL_SPEC


def l40s_numerical_fidelity_job() -> dict[str, Any]:
    """Remote body: load pretrained checkpoint; multi-input natural/frozen EQ."""
    import torch

    from routerinterp.fidelity.numerical_job import run_numerical_comparison_on_model
    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.numerical_estimate import PINNED_IMAGE_ID as _IMG
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.runtime.load import load_huginn_from_artifact

    imports = verify_local_imports()
    if not imports["ok"]:
        return {
            "status": "failed",
            "reason": "remote_import_unavailable",
            "import_report": imports,
            "raw_comparison": None,
            "preserve_raw_on_failure": True,
        }

    device = torch.device("cuda")
    dtype = torch.bfloat16
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    pins = load_huginn_pins()
    verify_local_checkpoint(artifact, pins)
    torch.cuda.reset_peak_memory_stats()
    model, meta = load_huginn_from_artifact(artifact, device=device, dtype=dtype)
    result = run_numerical_comparison_on_model(model, pretrained=True)
    device_name = torch.cuda.get_device_name(0)
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    placement = {
        "device_name": device_name,
        "dtype": str(dtype),
        "l40s": "L40S" in device_name.upper(),
        "bf16": dtype == torch.bfloat16,
        "cuda_available": True,
    }
    result["image_id_expected"] = _IMG
    result["artifact_dir"] = str(artifact)
    result["load_meta"] = meta if isinstance(meta, dict) else {"meta": meta}
    result["device_name"] = device_name
    result["dtype"] = str(dtype)
    result["placement"] = placement
    result["memory"] = {
        "max_memory_allocated_bytes": peak_alloc,
        "max_memory_reserved_bytes": peak_reserved,
        "max_memory_allocated_gib": peak_alloc / (1024**3),
        "max_memory_reserved_gib": peak_reserved / (1024**3),
    }
    result["no_checkpoint_redownload"] = True
    result["shared_weight_storage"] = True
    result["preserve_raw_on_failure"] = True
    # Acceptance reflects placement as well.
    acc = dict(result.get("acceptance") or {})
    acc["l40s"] = placement["l40s"]
    acc["bf16"] = placement["bf16"]
    acc["all_passed"] = bool(acc.get("all_passed")) and placement["l40s"] and placement[
        "bf16"
    ]
    result["acceptance"] = acc
    if not acc["all_passed"]:
        result["status"] = "failed"
    return result


def get_numerical_runtime(
    *,
    image_id: str | None = PINNED_IMAGE_ID,
) -> dict[str, Any]:
    global _numerical_runtime
    if _numerical_runtime is not None:
        return _numerical_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    assert_numerical_resources_equal()
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    app = modal.App(name=NUMERICAL_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **NUMERICAL_KWARGS,
    )(l40s_numerical_fidelity_job)
    _numerical_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "source_attach": list(ATTACHED_SOURCE_MODULES),
        "rebuild_dependencies": False,
        "models_volume": volume,
        "l40s_numerical_fidelity_job": registered,
        "function_qualname": l40s_numerical_fidelity_job.__qualname__,
        "kwargs": dict(NUMERICAL_KWARGS),
        "resource_spec": NUMERICAL_SPEC.__dict__,
    }
    return _numerical_runtime


def require_active_numerical_auth(run_id: str = NUMERICAL_RUN_ID) -> None:
    records = load_approvals()
    matches = [
        r for r in records if r.task_id == NUMERICAL_TASK_ID and r.run_id == run_id
    ]
    if matches and not is_activatable(matches[0]):
        raise PreflightError(
            f"Numerical authorization {run_id!r} is not active "
            f"(status={matches[0].status!r}); do not launch until activated "
            "after independent launch audit and explicit user approval"
        )
    lookup_approval(NUMERICAL_TASK_ID, run_id, records=records)


def construct_numerical_pipeline_locally() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    reset_numerical_runtime()
    spec = assert_numerical_resources_equal()
    plan = numerical_cost_plan()
    from routerinterp.execution.campaign_monitor import default_operation_limits
    from routerinterp.fidelity.monitored_launch import monitored_launch_protocol

    limits = default_operation_limits()
    watchdog = aggregate_watchdog_seconds(spec)
    monitor = monitored_launch_protocol()
    return {
        "app_name": NUMERICAL_APP_NAME,
        "run_id": NUMERICAL_RUN_ID,
        "task_id": NUMERICAL_TASK_ID,
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "function_qualname": l40s_numerical_fidelity_job.__qualname__,
        "kwargs": dict(NUMERICAL_KWARGS),
        "resource_spec": spec.__dict__,
        "resource_equality_enforced": True,
        "cost_plan": plan,
        "within_ceiling": plan["within_ceiling"],
        "aggregate_watchdog_seconds": watchdog,
        "monitor_deadlines": {
            "numerical_fidelity": limits.get("numerical_fidelity"),
            "aligned_with_aggregate_watchdog": (
                abs(float(limits.get("numerical_fidelity", -1)) - watchdog) < 1e-9
            ),
        },
        "monitor_protocol": monitor,
        "requires_detached_monitor_heartbeats": True,
        "requires_verified_termination": True,
        "authorized": plan.get("authorized", False),
        "status": plan.get("status", "proposed"),
        "remote_execution": False,
        "rebuild_dependencies": False,
        "no_full_benchmark_sweeps": True,
        "no_checkpoint_redownload": True,
        "no_T006": True,
        "guarded_lifecycle": True,
        "s2e_lifecycle_mirrored": True,
        "s2g_monitor_gates_enforced": True,
        "preserve_raw_on_failure": True,
    }


def consume_numerical_authorization(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> tuple[ResourceSpec, float]:
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    require_active_numerical_auth(authorization.run_id)
    _ = assert_live_workspace()
    spec = requested_spec or NUMERICAL_SPEC
    assert_numerical_resources_equal()
    if spec != NUMERICAL_SPEC:
        raise PreflightError(
            f"requested_spec {spec!r} != authorized NUMERICAL_SPEC {NUMERICAL_SPEC!r}"
        )
    if authorization.task_id != NUMERICAL_TASK_ID:
        raise PreflightError(
            f"task_id {authorization.task_id!r} != {NUMERICAL_TASK_ID}"
        )
    if authorization.run_id != NUMERICAL_RUN_ID:
        raise PreflightError(f"run_id {authorization.run_id!r} != {NUMERICAL_RUN_ID}")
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
                f"estimated ${amount:.6f} exceeds numerical ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        ledger.consume(record, amount)
    return spec, amount


def execute_l40s_numerical_fidelity(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Guarded numerical launch — blocked while authorization is proposed.

    Requires detached monitor heartbeats and verified Modal termination.
    Archives raw comparison results even when acceptance fails.
    """
    require_active_numerical_auth(authorization.run_id)
    assert_checkpoint_acquired()
    assert_numerical_resources_equal()

    runtime_dir = Path(
        os.environ.get("ROUTERINTERP_S0_RUNTIME_DIR", "/tmp/routerinterp_s0_runtime")
    ).expanduser().resolve()
    final_dir = Path(
        os.environ.get(
            "ROUTERINTERP_S0_FINAL_RECORDS_DIR", "/tmp/routerinterp_s0_final"
        )
    ).expanduser().resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    monitor_meta = start_numerical_monitor(
        runtime_dir=runtime_dir,
        final_dir=final_dir,
        poll_seconds=5.0,
        heartbeat_seconds=15.0,
    )

    git_sha = _git_sha()
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    remote_result: dict[str, Any] | None = None
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(NUMERICAL_SPEC),
        stop_fn=lambda: _stop_fn(app_holder["app"], app_id=app_holder.get("app_id")),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        watchdog.mark_stage(
            "monitor_detached_started",
            detail=str(monitor_meta.get("pid")),
        )
        write_runtime_record(
            "t005s2f_numerical_fidelity_inflight.json",
            {
                "status": "inflight",
                "operation": "numerical_fidelity",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
            },
        )
        spec, estimated = consume_numerical_authorization(
            authorization, requested_spec=requested_spec
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_numerical_runtime()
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
                    "t005s2f_numerical_fidelity_inflight.json",
                    {
                        "status": "inflight",
                        "operation": "numerical_fidelity",
                        "run_id": authorization.run_id,
                        "git_commit_sha": git_sha,
                        "workspace_id": WORKSPACE_ID,
                        "app_id": app_holder.get("app_id"),
                    },
                )
            heartbeat = wait_for_monitor_heartbeats(
                final_dir, min_heartbeats=1, timeout_seconds=60.0
            )
            if not heartbeat.get("ok"):
                raise PreflightError(
                    f"monitor heartbeat gate failed: {heartbeat!r}"
                )
            watchdog.mark_stage(
                "monitor_heartbeat_verified",
                detail=str(heartbeat.get("heartbeats")),
            )
            watchdog.mark_stage("app_started", detail=str(app_holder.get("app_id")))
            watchdog.raise_if_failed()
            remote_result = runtime["l40s_numerical_fidelity_job"].remote()
            # Always archive raw comparison before acceptance gate.
            promote_execution_record(
                "t005s2g_numerical_fidelity_raw.json",
                {
                    "status": "raw_archived",
                    "run_id": authorization.run_id,
                    "git_commit_sha": git_sha,
                    "app_id": app_holder.get("app_id"),
                    "raw": remote_result,
                },
            )
            evidence = _numerical_evidence_dir()
            write_json(
                evidence / "raw_comparison.json",
                remote_result.get("raw_comparison") or remote_result,
            )
            write_json(evidence / "remote_result.json", remote_result)
            accept_numerical_remote_result(remote_result)
            watchdog.mark_stage("remote_complete")
            stop_evidence = _stop_fn(app, app_id=app_holder.get("app_id"))
            term = verify_termination_evidence(
                {
                    **(stop_evidence or {}),
                    "app_id": app_holder.get("app_id"),
                    "evidence_app_id": (stop_evidence or {}).get("app_id")
                    or app_holder.get("app_id"),
                    "verified": bool(
                        (stop_evidence or {}).get("verified")
                        or (stop_evidence or {}).get("terminal_verified")
                    ),
                    "state": (stop_evidence or {}).get("state")
                    or (stop_evidence or {}).get("status"),
                }
            )
            if not term.get("ok"):
                raise PreflightError(
                    "verified termination gate failed: "
                    f"{term!r} evidence={stop_evidence!r}"
                )
            watchdog.mark_stage("termination_verified", detail=str(term.get("state")))
            payload = {
                "status": "ok",
                "operation": "numerical_fidelity",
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
                "monitor_launch": monitor_meta,
                "monitor_heartbeats": heartbeat,
                "termination_evidence": stop_evidence,
                "termination_verification": term,
                "result": remote_result,
                "raw_comparison_archived": True,
                "no_full_benchmark_sweeps": True,
                "no_checkpoint_redownload": True,
            }
            promote_execution_record(
                "t005s2g_numerical_fidelity_result.json", payload
            )
            write_json(evidence / "execute_result.json", payload)
            return payload
    except BaseException as exc:
        failure = _failure_payload(
            operation="numerical_fidelity",
            authorization=authorization,
            git_sha=git_sha,
            app_holder=app_holder,
            watchdog=watchdog,
            error=exc,
        )
        if remote_result is not None:
            failure["raw_comparison"] = remote_result.get("raw_comparison")
            failure["remote_result"] = remote_result
            failure["preserve_raw_on_failure"] = True
            evidence = _numerical_evidence_dir()
            write_json(
                evidence / "raw_comparison.json",
                remote_result.get("raw_comparison") or remote_result,
            )
            write_json(evidence / "remote_result_on_failure.json", remote_result)
        _persist_failure_and_cancel(
            "t005s2g_numerical_fidelity_failure.json",
            failure,
        )
        raise
    finally:
        stop_numerical_monitor(final_dir)
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()
