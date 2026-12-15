"""Guarded L40S differential-study Modal entrypoint (ITR-01-R2).

Pinned prompts + SHA-256 digests + execution Git SHA. Checkpoints on the
existing models volume with observable durable commits. Detached launch,
authorization consumption, cloud timeout, monitoring, verified termination.
Stock FA2 install attempt is a separate ≤$5 envelope.
"""

from __future__ import annotations

import json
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
from routerinterp.fidelity.behavioral_scoring import run_behavioral_subset_scoring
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
from routerinterp.fidelity.differential_job import (
    CHECKPOINT_VOLUME_SUBDIR,
    PINNED_SELECTION_SHA256,
    load_pinned_differential_prompts,
    run_l40s_differential_remote_body,
)
from routerinterp.fidelity.monitored_launch import (
    monitored_launch_protocol,
    start_numerical_monitor,
    stop_numerical_monitor,
    verify_termination_evidence,
    wait_for_monitor_heartbeats,
)
from routerinterp.fidelity.stock_fa2_install_job import (
    STOCK_FA2_RUN_ID,
    STOCK_FA2_TASK_ID,
    run_stock_fa2_install_attempt,
)
from routerinterp.fidelity.stock_xllm_modal_feasibility import (
    investigate_stock_xllm_fa2_on_modal,
    path_c_d_shared_numerical_dependencies,
)
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)

DIFFERENTIAL_EVIDENCE_DIR = Path("execution_records/itr01_r2")

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

DIFFERENTIAL_APP_NAME = "routerinterp-pytorch-l40s-differential-study"
STOCK_FA2_APP_NAME = "routerinterp-pytorch-l40s-stock-fa2-install"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

DIFFERENTIAL_SPEC = l40s_differential_spec()
DIFFERENTIAL_KWARGS = function_kwargs_from_spec(DIFFERENTIAL_SPEC)

_differential_runtime: dict[str, Any] | None = None
_stock_fa2_runtime: dict[str, Any] | None = None

def reset_differential_runtime() -> None:
    global _differential_runtime, _stock_fa2_runtime
    _differential_runtime = None
    _stock_fa2_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _evidence_dir() -> Path:
    path = repo_root() / DIFFERENTIAL_EVIDENCE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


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
            f"No differential authorization for {DIFFERENTIAL_TASK_ID}/{run_id}"
        )
    if not is_activatable(matches[0]):
        raise PreflightError(
            f"Differential authorization {run_id!r} is not active "
            f"(status={matches[0].status!r})"
        )
    lookup_approval(DIFFERENTIAL_TASK_ID, run_id, records=records)


def require_active_stock_fa2_auth(run_id: str = STOCK_FA2_RUN_ID) -> None:
    records = load_approvals()
    matches = [
        r for r in records if r.task_id == STOCK_FA2_TASK_ID and r.run_id == run_id
    ]
    if not matches:
        raise PreflightError(
            f"No stock-FA2 authorization for {STOCK_FA2_TASK_ID}/{run_id}"
        )
    if not is_activatable(matches[0]):
        raise PreflightError(
            f"Stock-FA2 authorization {run_id!r} is not active "
            f"(status={matches[0].status!r})"
        )
    lookup_approval(STOCK_FA2_TASK_ID, run_id, records=records)


def l40s_differential_study_job(
    prompts_json: str,
    git_commit_sha: str,
    selection_sha256: str,
    prompts_file_sha256: str,
) -> dict[str, Any]:
    """Remote body: pinned prompts, shared weights, volume checkpoints, behavioral."""
    import modal as modal_mod

    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)

    def _flush() -> None:
        volume.commit()

    prompts = json.loads(prompts_json)
    if not isinstance(prompts, list) or not prompts:
        raise RuntimeError("pinned prompts_json empty or invalid")
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA not provided to remote job")
    if selection_sha256 != PINNED_SELECTION_SHA256:
        raise RuntimeError(
            "selection_sha256 mismatch: "
            f"{selection_sha256} != {PINNED_SELECTION_SHA256}"
        )

    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    ckpt_root = Path(VOLUME_MOUNT) / CHECKPOINT_VOLUME_SUBDIR

    def _behavioral(model: Any, device: Any) -> dict[str, Any]:
        return run_behavioral_subset_scoring(model, device=device)

    result = run_l40s_differential_remote_body(
        artifact_dir=artifact,
        prompts=prompts,
        checkpoint_root=ckpt_root,
        run_id=DIFFERENTIAL_RUN_ID,
        git_commit_sha=str(git_commit_sha),
        selection_sha256=str(selection_sha256),
        prompts_file_sha256=prompts_file_sha256,
        on_durable_flush=_flush,
        behavioral_runner=_behavioral,
    )
    _flush()
    result["function_qualname"] = l40s_differential_study_job.__qualname__
    result["retries"] = 0
    result["volume_commit_observed"] = True
    return result


def l40s_stock_fa2_install_job() -> dict[str, Any]:
    """Remote ≤$5 stock xLLM+FA2 install attempt (no FA3)."""
    return run_stock_fa2_install_attempt(allow_pip=True)



def _authorization_status_snapshot(run_id: str = DIFFERENTIAL_RUN_ID) -> str:
    records = load_approvals()
    matches = [
        r
        for r in records
        if r.task_id == DIFFERENTIAL_TASK_ID and r.run_id == run_id
    ]
    if not matches:
        return "missing"
    return str(matches[0].status)


def construct_differential_pipeline_locally() -> dict[str, Any]:
    """Build the detached Modal plan without launching."""
    reset_differential_runtime()
    spec = assert_differential_resources_equal()
    plan = differential_cost_plan()
    watchdog = aggregate_watchdog_seconds(spec)
    monitor = monitored_launch_protocol()
    modal_fa2 = investigate_stock_xllm_fa2_on_modal()
    shared = path_c_d_shared_numerical_dependencies()
    prompts, meta = load_pinned_differential_prompts()
    return {
        "app_name": DIFFERENTIAL_APP_NAME,
        "run_id": DIFFERENTIAL_RUN_ID,
        "task_id": DIFFERENTIAL_TASK_ID,
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "checkpoint_volume_subdir": CHECKPOINT_VOLUME_SUBDIR,
        "checkpoint_on_models_volume": True,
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
        "pinned_prompts": {
            "n": len(prompts),
            "selection_sha256": meta["selection_sha256"],
            "file_sha256": meta["file_sha256"],
            "regenerated_remotely": False,
        },
        "stock_xllm_fa2_modal": modal_fa2,
        "path_c_d_shared_kernels": shared,
        "authorization_status": _authorization_status_snapshot(),
        "authorized": False,
        "remote_execution": False,
        "paid_execution": False,
        "retries": 0,
        "no_automatic_retries": True,
        "no_T006": True,
        "guarded_lifecycle": True,
        "fa3_forbidden": True,
        "placeholder_replaced": True,
        "single_allocation": True,
        "flash_fail_closed": True,
        "source_attach_modules": list(ATTACHED_SOURCE_MODULES),
        "modal_sdk_available": modal is not None,
        "ok": True,
    }


def consume_differential_authorization(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> tuple[ResourceSpec, float]:
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    require_active_differential_auth(authorization.run_id)
    _ = assert_live_workspace()
    spec = requested_spec or DIFFERENTIAL_SPEC
    assert_differential_resources_equal()
    if spec != DIFFERENTIAL_SPEC:
        raise PreflightError(
            f"requested_spec {spec!r} != authorized DIFFERENTIAL_SPEC"
        )
    if authorization.task_id != DIFFERENTIAL_TASK_ID:
        raise PreflightError(
            f"task_id {authorization.task_id!r} != {DIFFERENTIAL_TASK_ID}"
        )
    if authorization.run_id != DIFFERENTIAL_RUN_ID:
        raise PreflightError(
            f"run_id {authorization.run_id!r} != {DIFFERENTIAL_RUN_ID}"
        )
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
                f"estimated ${amount:.6f} exceeds differential ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        ledger.consume(record, amount)
    return spec, amount


def consume_stock_fa2_authorization(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> tuple[ResourceSpec, float]:
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    require_active_stock_fa2_auth(authorization.run_id)
    _ = assert_live_workspace()
    spec = requested_spec or DIFFERENTIAL_SPEC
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
                f"estimated ${amount:.6f} exceeds stock-FA2 ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        ledger.consume(record, amount)
    return spec, amount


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
    require_active_differential_auth()
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
        # Archived predictions for behavioral agreement gates.
        archive = repo_root() / "execution_records" / "t005s2j"
        if archive.is_dir():
            image = image.add_local_dir(
                str(archive), remote_path="/root/execution_records/t005s2j"
            )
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


def get_stock_fa2_runtime(
    *,
    image_id: str | None = PINNED_IMAGE_ID,
) -> dict[str, Any]:
    global _stock_fa2_runtime
    if _stock_fa2_runtime is not None:
        return _stock_fa2_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    require_active_stock_fa2_auth()
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    app = modal.App(name=STOCK_FA2_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **DIFFERENTIAL_KWARGS,
    )(l40s_stock_fa2_install_job)
    _stock_fa2_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "models_volume": volume,
        "job": registered,
    }
    return _stock_fa2_runtime


def execute_l40s_differential_study(
    authorization: Authorization | None = None,
) -> dict[str, Any]:
    """Detached differential launch with auth consume, monitor, termination."""
    if authorization is None:
        raise PreflightError(
            "ITR-01-R2 differential execution refused: authorization missing"
        )
    require_active_differential_auth(authorization.run_id)
    assert_checkpoint_acquired()
    assert_differential_resources_equal()

    prompts, meta = load_pinned_differential_prompts()
    git_sha = _git_sha()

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

    evidence = _evidence_dir()
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    remote_result: dict[str, Any] | None = None
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(DIFFERENTIAL_SPEC),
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
            "itr01_r2_differential_inflight.json",
            {
                "status": "inflight",
                "operation": "differential_study",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "selection_sha256": meta["selection_sha256"],
            },
        )
        spec, estimated = consume_differential_authorization(authorization)
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_differential_runtime()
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
            heartbeat = wait_for_monitor_heartbeats(
                final_dir, min_heartbeats=1, timeout_seconds=60.0
            )
            if not heartbeat.get("ok"):
                raise PreflightError(f"monitor heartbeat gate failed: {heartbeat!r}")
            watchdog.mark_stage(
                "monitor_heartbeat_verified",
                detail=str(heartbeat.get("heartbeats")),
            )
            watchdog.mark_stage("app_started", detail=str(app_holder.get("app_id")))
            watchdog.raise_if_failed()
            remote_result = runtime["job"].remote(
                prompts_json=json.dumps(prompts),
                git_commit_sha=git_sha,
                selection_sha256=meta["selection_sha256"],
                prompts_file_sha256=meta["file_sha256"],
            )
            promote_execution_record(
                "itr01_r2_differential_raw.json",
                {
                    "status": "raw_archived",
                    "run_id": authorization.run_id,
                    "git_commit_sha": git_sha,
                    "app_id": app_holder.get("app_id"),
                    "raw": remote_result,
                },
            )
            write_json(evidence / "raw_differential.json", remote_result or {})
            write_json(
                evidence / "aggregates.json",
                (remote_result or {}).get("aggregates") or {},
            )
            if (remote_result or {}).get("behavioral") is not None:
                write_json(
                    evidence / "behavioral_scoring.json",
                    remote_result["behavioral"],
                )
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
                    f"verified termination gate failed: {term!r}"
                )
            watchdog.mark_stage("termination_verified", detail=str(term.get("state")))
            payload = {
                "status": "ok",
                "operation": "differential_study",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "selection_sha256": meta["selection_sha256"],
                "prompts_file_sha256": meta["file_sha256"],
                "estimated_cost_usd": estimated,
                "workspace_id": WORKSPACE_ID,
                "app_id": app_holder.get("app_id"),
                "image_id": runtime.get("image_id"),
                "resource_equality_enforced": True,
                "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
                "watchdog_stages": list(watchdog.stages),
                "monitor_launch": monitor_meta,
                "monitor_heartbeats": heartbeat,
                "termination_evidence": stop_evidence,
                "termination_verification": term,
                "result": remote_result,
                "ok_scientific": bool((remote_result or {}).get("ok_scientific")),
                "ok_coverage": bool((remote_result or {}).get("ok_coverage")),
                "raw_archived": True,
                "no_T006": True,
                "no_automatic_retries": True,
            }
            promote_execution_record("itr01_r2_differential_result.json", payload)
            write_json(evidence / "execute_result.json", payload)
            return payload
    except BaseException as exc:
        failure = {
            "status": "failed",
            "operation": "differential_study",
            "run_id": authorization.run_id,
            "git_commit_sha": git_sha,
            "app_id": app_holder.get("app_id"),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "watchdog_stages": list(watchdog.stages) if watchdog else [],
            "preserve_raw_on_failure": remote_result is not None,
            "remote_result": remote_result,
        }
        write_json(evidence / "failure.json", failure)
        promote_execution_record("itr01_r2_differential_failure.json", failure)
        if app_holder.get("app_id") or app_holder.get("app"):
            try:
                _stop_fn(app_holder.get("app"), app_id=app_holder.get("app_id"))
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        stop_numerical_monitor(final_dir)
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()


def execute_stock_fa2_install(
    authorization: Authorization | None = None,
) -> dict[str, Any]:
    """Detached ≤$5 stock FA2 install attempt; archive success or failure."""
    if authorization is None:
        raise PreflightError("stock FA2 install refused: authorization missing")
    require_active_stock_fa2_auth(authorization.run_id)
    git_sha = _git_sha()
    evidence = _evidence_dir()
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    remote_result: dict[str, Any] | None = None
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(DIFFERENTIAL_SPEC),
        stop_fn=lambda: _stop_fn(app_holder["app"], app_id=app_holder.get("app_id")),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        spec, estimated = consume_stock_fa2_authorization(authorization)
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_stock_fa2_runtime()
        app = runtime["app"]
        app_holder["app"] = app
        with app.run():
            captured_id = getattr(app, "app_id", None)
            if captured_id:
                app_holder["app_id"] = str(captured_id)
            remote_result = runtime["job"].remote()
            write_json(evidence / "stock_fa2_install_raw.json", remote_result or {})
            stop_evidence = _stop_fn(app, app_id=app_holder.get("app_id"))
            payload = {
                "status": "ok",
                "operation": "stock_fa2_install",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "estimated_cost_usd": estimated,
                "app_id": app_holder.get("app_id"),
                "termination_evidence": stop_evidence,
                "result": remote_result,
                "stock_install_succeeded": bool(
                    (remote_result or {}).get("stock_install_succeeded")
                ),
                "stock_kernel_equivalence_claimed": False,
                "automatic_f2_clearance": False,
                "fa3_forbidden": True,
                "no_automatic_retries": True,
            }
            write_json(evidence / "stock_fa2_install_result.json", payload)
            promote_execution_record("itr01_r2_stock_fa2_result.json", payload)
            return payload
    except BaseException as exc:
        failure = {
            "status": "failed",
            "operation": "stock_fa2_install",
            "run_id": authorization.run_id,
            "git_commit_sha": git_sha,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "remote_result": remote_result,
            "stock_kernel_equivalence_claimed": False,
            "automatic_f2_clearance": False,
        }
        write_json(evidence / "stock_fa2_install_failure.json", failure)
        promote_execution_record("itr01_r2_stock_fa2_failure.json", failure)
        raise
    finally:
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()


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


def dump_prepare_snapshot() -> str:
    return json.dumps(
        construct_differential_pipeline_locally(), indent=2, sort_keys=True
    )
