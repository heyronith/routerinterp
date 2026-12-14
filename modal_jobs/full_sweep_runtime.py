"""Guarded L40S full-benchmark Modal entrypoints (T005-S2-H-R1).

Mirrors the S2-G guarded lifecycle: detached campaign-monitor heartbeats,
verified termination, resource-equality, and refuse-while-proposed.
Separate entrypoints for full HellaSwag and full paired ARC-Easy. Item-level
checkpoints persist on the models volume. Importing this module does not
launch jobs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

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
from routerinterp.fidelity.full_sweep_data import (
    FULL_SWEEP_DATA_REMOTE_DIR,
    attach_full_sweep_data_to_image,
    default_staging_dir,
    load_attached_full_sweep_paths,
    stage_full_sweep_datasets,
    volume_checkpoint_root,
)
from routerinterp.fidelity.full_sweep_job import (
    accept_arc_easy_full_result,
    accept_hellaswag_full_result,
    load_items_from_normalized_jsonl,
    make_arc_easy_store,
    make_hellaswag_store,
    run_arc_easy_paired_checkpointed,
    run_hellaswag_checkpointed,
)
from routerinterp.fidelity.full_sweep_monitor import (
    full_sweep_monitor_protocol,
    start_full_sweep_monitor,
    stop_full_sweep_monitor,
    wait_for_monitor_heartbeats,
)
from routerinterp.fidelity.monitored_launch import verify_termination_evidence
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.full_sweep_estimate import (
    ARC_RUN_ID,
    ARC_TASK_ID,
    HS_RUN_ID,
    HS_TASK_ID,
    PINNED_IMAGE_ID,
    arc_easy_full_cost_plan,
    hellaswag_full_cost_plan,
    l40s_arc_easy_full_spec,
    l40s_hellaswag_full_spec,
)

FULL_SWEEP_EVIDENCE_DIR = Path("execution_records/t005s2h_r1")

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

HS_APP_NAME = "routerinterp-pytorch-l40s-hellaswag-full"
ARC_APP_NAME = "routerinterp-pytorch-l40s-arc-easy-paired-full"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

HS_SPEC = l40s_hellaswag_full_spec()
HS_KWARGS = function_kwargs_from_spec(HS_SPEC)
ARC_SPEC = l40s_arc_easy_full_spec()
ARC_KWARGS = function_kwargs_from_spec(ARC_SPEC)

_hs_runtime: dict[str, Any] | None = None
_arc_runtime: dict[str, Any] | None = None

BenchmarkName = Literal["hellaswag_full", "arc_easy_paired_full"]


def reset_full_sweep_runtimes() -> None:
    global _hs_runtime, _arc_runtime
    _hs_runtime = None
    _arc_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _stop_fn(app: Any | None, *, app_id: str | None = None) -> dict[str, Any]:
    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(
            detail="full_sweep stop_fn before app_id capture"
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


def _evidence_dir(root: Path | None = None) -> Path:
    path = (root or repo_root()) / FULL_SWEEP_EVIDENCE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _persist_failure(
    name: str,
    payload: dict[str, Any],
    *,
    root: Path | None = None,
) -> Path:
    write_runtime_record(name, payload)
    promoted = promote_execution_record(name, payload)
    evidence = _evidence_dir(root)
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
            "cancellation_evidence": payload.get("cancellation_evidence"),
            "authorization_status": "proposed",
            "paid_execution": False,
        },
    )
    return promoted


def assert_hellaswag_resources_equal() -> ResourceSpec:
    if function_kwargs_from_spec(HS_SPEC) != HS_KWARGS:
        raise PreflightError("HS function kwargs drifted from HS_SPEC")
    matches = [
        r for r in load_approvals() if r.task_id == HS_TASK_ID and r.run_id == HS_RUN_ID
    ]
    if len(matches) != 1:
        raise PreflightError(f"expected one HS approval; found {len(matches)}")
    if matches[0].resource_envelope() != HS_SPEC:
        raise PreflightError("HS approval envelope != application resources")
    return HS_SPEC


def assert_arc_resources_equal() -> ResourceSpec:
    if function_kwargs_from_spec(ARC_SPEC) != ARC_KWARGS:
        raise PreflightError("ARC function kwargs drifted from ARC_SPEC")
    matches = [
        r
        for r in load_approvals()
        if r.task_id == ARC_TASK_ID and r.run_id == ARC_RUN_ID
    ]
    if len(matches) != 1:
        raise PreflightError(f"expected one ARC approval; found {len(matches)}")
    if matches[0].resource_envelope() != ARC_SPEC:
        raise PreflightError("ARC approval envelope != application resources")
    return ARC_SPEC


def _remote_volume_flush() -> None:
    """Commit the models volume from inside a remote container when available."""
    if modal is None:
        return
    try:
        modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False).commit()
    except Exception:  # noqa: BLE001 — flush is best-effort inside the job
        return


def l40s_hellaswag_full_job() -> dict[str, Any]:
    """Remote body: full HellaSwag with durable item checkpoints on the volume."""
    import torch

    from routerinterp.models.checkpoint import verify_local_checkpoint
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
    attached = load_attached_full_sweep_paths(FULL_SWEEP_DATA_REMOTE_DIR)
    items, digest = load_items_from_normalized_jsonl(
        attached["hellaswag_jsonl"], kind="hellaswag"
    )
    expected = attached["manifest"]["hellaswag"]["normalized_sha256"]
    if digest != expected:
        raise RuntimeError(f"HellaSwag digest mismatch: {digest} != {expected}")

    ckpt_root = volume_checkpoint_root(VOLUME_MOUNT, benchmark="hellaswag_full")
    store = make_hellaswag_store(
        ckpt_root,
        dataset_sha256=digest,
        git_commit_sha=os.environ.get("ROUTERINTERP_GIT_SHA"),
        run_id=HS_RUN_ID,
        on_durable_flush=_remote_volume_flush,
        flush_every=8,
    )
    scored = run_hellaswag_checkpointed(
        model,
        tokenizer=tokenizer,
        items=items,
        store=store,
        device=device,
    )
    device_name = torch.cuda.get_device_name(0)
    placement = {
        "device_name": device_name,
        "dtype": str(dtype),
        "l40s": "L40S" in device_name.upper(),
        "bf16": dtype == torch.bfloat16,
    }
    accept_hellaswag_full_result(scored)
    return {
        "status": "ok",
        "benchmark": "hellaswag_full",
        "result": scored,
        "placement": placement,
        "load_meta": meta if isinstance(meta, dict) else {"meta": meta},
        "dataset_sha256": digest,
        "checkpoint_root": str(ckpt_root),
        "no_checkpoint_redownload": True,
        "no_remote_parquet_download": True,
        "image_id_expected": PINNED_IMAGE_ID,
    }


def l40s_arc_easy_paired_full_job() -> dict[str, Any]:
    """Remote body: full paired ARC-Easy with durable item checkpoints."""
    import torch

    from routerinterp.models.checkpoint import verify_local_checkpoint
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
    attached = load_attached_full_sweep_paths(FULL_SWEEP_DATA_REMOTE_DIR)
    items, digest = load_items_from_normalized_jsonl(
        attached["arc_easy_jsonl"], kind="arc_easy"
    )
    expected = attached["manifest"]["arc_easy"]["normalized_sha256"]
    if digest != expected:
        raise RuntimeError(f"ARC digest mismatch: {digest} != {expected}")

    ckpt_root = volume_checkpoint_root(
        VOLUME_MOUNT, benchmark="arc_easy_paired_full"
    )
    store = make_arc_easy_store(
        ckpt_root,
        dataset_sha256=digest,
        git_commit_sha=os.environ.get("ROUTERINTERP_GIT_SHA"),
        run_id=ARC_RUN_ID,
        on_durable_flush=_remote_volume_flush,
        flush_every=8,
    )
    scored = run_arc_easy_paired_checkpointed(
        model,
        tokenizer=tokenizer,
        items=items,
        store=store,
        device=device,
    )
    device_name = torch.cuda.get_device_name(0)
    placement = {
        "device_name": device_name,
        "dtype": str(dtype),
        "l40s": "L40S" in device_name.upper(),
        "bf16": dtype == torch.bfloat16,
    }
    accept_arc_easy_full_result(scored)
    return {
        "status": "ok",
        "benchmark": "arc_easy_paired_full",
        "result": scored,
        "placement": placement,
        "load_meta": meta if isinstance(meta, dict) else {"meta": meta},
        "dataset_sha256": digest,
        "checkpoint_root": str(ckpt_root),
        "no_checkpoint_redownload": True,
        "no_remote_parquet_download": True,
        "image_id_expected": PINNED_IMAGE_ID,
        "appendix_c_paired": True,
    }


def get_hellaswag_full_runtime(
    *,
    image_id: str | None = PINNED_IMAGE_ID,
    staging_dir: Path | str | None = None,
) -> dict[str, Any]:
    global _hs_runtime
    if _hs_runtime is not None:
        return _hs_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    assert_hellaswag_resources_equal()
    staged = stage_full_sweep_datasets(
        dest=Path(staging_dir) if staging_dir else default_staging_dir()
    )
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    image = attach_full_sweep_data_to_image(image, staged["staging_dir"])
    app = modal.App(name=HS_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **HS_KWARGS,
    )(l40s_hellaswag_full_job)
    _hs_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "source_attach": list(ATTACHED_SOURCE_MODULES),
        "full_sweep_data": staged,
        "models_volume": volume,
        "job": registered,
        "function_qualname": l40s_hellaswag_full_job.__qualname__,
        "kwargs": dict(HS_KWARGS),
        "resource_spec": HS_SPEC.__dict__,
        "benchmark": "hellaswag_full",
    }
    return _hs_runtime


def get_arc_easy_full_runtime(
    *,
    image_id: str | None = PINNED_IMAGE_ID,
    staging_dir: Path | str | None = None,
) -> dict[str, Any]:
    global _arc_runtime
    if _arc_runtime is not None:
        return _arc_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    assert_arc_resources_equal()
    staged = stage_full_sweep_datasets(
        dest=Path(staging_dir) if staging_dir else default_staging_dir()
    )
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    image = attach_full_sweep_data_to_image(image, staged["staging_dir"])
    app = modal.App(name=ARC_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **ARC_KWARGS,
    )(l40s_arc_easy_paired_full_job)
    _arc_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "source_attach": list(ATTACHED_SOURCE_MODULES),
        "full_sweep_data": staged,
        "models_volume": volume,
        "job": registered,
        "function_qualname": l40s_arc_easy_paired_full_job.__qualname__,
        "kwargs": dict(ARC_KWARGS),
        "resource_spec": ARC_SPEC.__dict__,
        "benchmark": "arc_easy_paired_full",
    }
    return _arc_runtime


def require_active_full_sweep_auth(
    *,
    task_id: str,
    run_id: str,
) -> None:
    records = load_approvals()
    matches = [r for r in records if r.task_id == task_id and r.run_id == run_id]
    if matches and not is_activatable(matches[0]):
        raise PreflightError(
            f"Full-sweep authorization {run_id!r} is not active "
            f"(status={matches[0].status!r}); do not launch until activated "
            "after independent launch audit and explicit user approval"
        )
    lookup_approval(task_id, run_id, records=records)


def construct_hellaswag_full_pipeline_locally() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    reset_full_sweep_runtimes()
    spec = assert_hellaswag_resources_equal()
    plan = hellaswag_full_cost_plan()
    from routerinterp.execution.campaign_monitor import default_operation_limits

    limits = default_operation_limits()
    watchdog = aggregate_watchdog_seconds(spec)
    monitor = full_sweep_monitor_protocol()
    return {
        "app_name": HS_APP_NAME,
        "run_id": HS_RUN_ID,
        "task_id": HS_TASK_ID,
        "benchmark": "hellaswag_full",
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "function_qualname": l40s_hellaswag_full_job.__qualname__,
        "kwargs": dict(HS_KWARGS),
        "resource_spec": spec.__dict__,
        "resource_equality_enforced": True,
        "cost_plan": plan,
        "within_ceiling": plan["within_ceiling"],
        "aggregate_watchdog_seconds": watchdog,
        "monitor_deadlines": {
            "hellaswag_full": limits.get("hellaswag_full"),
            "aligned_with_aggregate_watchdog": (
                abs(float(limits.get("hellaswag_full", -1)) - watchdog) < 1e-9
            ),
        },
        "monitor_protocol": monitor,
        "requires_detached_monitor_heartbeats": True,
        "requires_verified_termination": True,
        "requires_complete_dataset_coverage": True,
        "requires_item_level_checkpointing": True,
        "durable_volume_checkpoints": True,
        "authorized": plan.get("authorized", False),
        "status": plan.get("status", "proposed"),
        "remote_execution": False,
        "rebuild_dependencies": False,
        "no_checkpoint_redownload": True,
        "no_T006": True,
        "guarded_lifecycle": True,
        "s2g_lifecycle_mirrored": True,
        "s2g_monitor_gates_enforced": True,
    }


def construct_arc_easy_full_pipeline_locally() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    reset_full_sweep_runtimes()
    spec = assert_arc_resources_equal()
    plan = arc_easy_full_cost_plan()
    from routerinterp.execution.campaign_monitor import default_operation_limits

    limits = default_operation_limits()
    watchdog = aggregate_watchdog_seconds(spec)
    monitor = full_sweep_monitor_protocol()
    return {
        "app_name": ARC_APP_NAME,
        "run_id": ARC_RUN_ID,
        "task_id": ARC_TASK_ID,
        "benchmark": "arc_easy_paired_full",
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "function_qualname": l40s_arc_easy_paired_full_job.__qualname__,
        "kwargs": dict(ARC_KWARGS),
        "resource_spec": spec.__dict__,
        "resource_equality_enforced": True,
        "cost_plan": plan,
        "within_ceiling": plan["within_ceiling"],
        "aggregate_watchdog_seconds": watchdog,
        "monitor_deadlines": {
            "arc_easy_paired_full": limits.get("arc_easy_paired_full"),
            "aligned_with_aggregate_watchdog": (
                abs(float(limits.get("arc_easy_paired_full", -1)) - watchdog) < 1e-9
            ),
        },
        "monitor_protocol": monitor,
        "requires_detached_monitor_heartbeats": True,
        "requires_verified_termination": True,
        "requires_complete_dataset_coverage": True,
        "requires_item_level_checkpointing": True,
        "requires_paired_arc_alignment": True,
        "durable_volume_checkpoints": True,
        "authorized": plan.get("authorized", False),
        "status": plan.get("status", "proposed"),
        "remote_execution": False,
        "rebuild_dependencies": False,
        "no_checkpoint_redownload": True,
        "no_T006": True,
        "guarded_lifecycle": True,
        "s2g_lifecycle_mirrored": True,
        "s2g_monitor_gates_enforced": True,
        "appendix_c_paired": True,
    }


def consume_full_sweep_authorization(
    authorization: Authorization,
    *,
    task_id: str,
    run_id: str,
    application_spec: ResourceSpec,
) -> tuple[ResourceSpec, float]:
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    require_active_full_sweep_auth(task_id=task_id, run_id=run_id)
    _ = assert_live_workspace()
    if authorization.task_id != task_id:
        raise PreflightError(f"task_id {authorization.task_id!r} != {task_id}")
    if authorization.run_id != run_id:
        raise PreflightError(f"run_id {authorization.run_id!r} != {run_id}")
    path = ledger_path()
    with exclusive_ledger(path):
        ledger = Ledger.load(path)
        estimate = validate_preflight(
            authorization,
            application_spec,
            application_spec=application_spec,
            ledger=ledger,
        )
        record = lookup_approval(authorization.task_id, authorization.run_id)
        amount = float(estimate.total_usd)
        if amount > float(record.max_budget_usd) + 1e-9:
            raise PreflightError(
                f"estimated ${amount:.6f} exceeds ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        ledger.consume(record, amount)
    return application_spec, amount


def _execute_full_sweep(
    authorization: Authorization,
    *,
    benchmark: BenchmarkName,
) -> dict[str, Any]:
    if benchmark == "hellaswag_full":
        task_id, run_id = HS_TASK_ID, HS_RUN_ID
        spec = HS_SPEC
        operation = "hellaswag_full"
        get_runtime = get_hellaswag_full_runtime
        assert_resources = assert_hellaswag_resources_equal
        accept = accept_hellaswag_full_result
        result_name = "t005s2h_hellaswag_full_result.json"
        failure_name = "t005s2h_hellaswag_full_failure.json"
        inflight_name = "t005s2h_hellaswag_full_inflight.json"
    else:
        task_id, run_id = ARC_TASK_ID, ARC_RUN_ID
        spec = ARC_SPEC
        operation = "arc_easy_paired_full"
        get_runtime = get_arc_easy_full_runtime
        assert_resources = assert_arc_resources_equal
        accept = accept_arc_easy_full_result
        result_name = "t005s2h_arc_easy_paired_full_result.json"
        failure_name = "t005s2h_arc_easy_paired_full_failure.json"
        inflight_name = "t005s2h_arc_easy_paired_full_inflight.json"

    require_active_full_sweep_auth(task_id=task_id, run_id=run_id)
    assert_checkpoint_acquired()
    assert_resources()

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
    monitor_meta = start_full_sweep_monitor(
        runtime_dir=runtime_dir,
        final_dir=final_dir,
        operation=operation,
        poll_seconds=5.0,
        heartbeat_seconds=15.0,
    )

    git_sha = _git_sha()
    os.environ["ROUTERINTERP_GIT_SHA"] = git_sha
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    remote_result: dict[str, Any] | None = None
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(spec),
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
            inflight_name,
            {
                "status": "inflight",
                "operation": operation,
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
            },
        )
        _spec, estimated = consume_full_sweep_authorization(
            authorization,
            task_id=task_id,
            run_id=run_id,
            application_spec=spec,
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_runtime()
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
                    inflight_name,
                    {
                        "status": "inflight",
                        "operation": operation,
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
            remote_result = runtime["job"].remote()
            # Persist volume checkpoints written by the remote job.
            volume.commit()
            watchdog.mark_stage("volume_checkpoints_committed")
            accept(remote_result.get("result") if remote_result else None)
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
                "operation": operation,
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
                "durable_volume_checkpoints": True,
                "no_checkpoint_redownload": True,
                "no_T006": True,
            }
            promote_execution_record(result_name, payload)
            write_json(_evidence_dir() / f"{operation}_execute_result.json", payload)
            return payload
    except BaseException as exc:
        _persist_failure(
            failure_name,
            _failure_payload(
                operation=operation,
                authorization=authorization,
                git_sha=git_sha,
                app_holder=app_holder,
                watchdog=watchdog,
                error=exc,
            ),
        )
        raise
    finally:
        stop_full_sweep_monitor(final_dir)
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()


def execute_l40s_hellaswag_full(authorization: Authorization) -> dict[str, Any]:
    """Guarded full HellaSwag launch — blocked while authorization is proposed."""
    return _execute_full_sweep(authorization, benchmark="hellaswag_full")


def execute_l40s_arc_easy_paired_full(authorization: Authorization) -> dict[str, Any]:
    """Guarded full paired ARC-Easy launch — blocked while authorization proposed."""
    return _execute_full_sweep(authorization, benchmark="arc_easy_paired_full")
