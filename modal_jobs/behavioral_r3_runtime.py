"""Guarded L40S Path-C behavioral-only Modal entrypoint (ITR-01-R3).

Maximum $3. No stock xLLM install, no differential rerun, no retries, no T006.
Validates local hash-verified inputs and archived prediction coverage before
authorization consumption / GPU spawn.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import (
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
from routerinterp.fidelity.behavioral_path_c_carryover import (
    run_path_c_b1_carryover_scoring,
    slim_carryover_result,
    write_item_results_jsonl,
)
from routerinterp.fidelity.behavioral_r3_estimate import (
    BEHAVIORAL_RUN_ID,
    BEHAVIORAL_TASK_ID,
    PINNED_IMAGE_ID,
    behavioral_cost_plan,
    l40s_behavioral_spec,
)
from routerinterp.fidelity.calibration_runtime import (
    ATTACHED_SOURCE_MODULES,
    attach_current_source_to_existing_image,
    write_json,
)
from routerinterp.fidelity.differential_job import (
    load_pretrained_shared_model,
    validate_l40s_bf16_placement,
)
from routerinterp.fidelity.monitored_launch import (
    monitored_launch_protocol,
    start_numerical_monitor,
    stop_numerical_monitor,
    verify_termination_evidence,
    wait_for_monitor_heartbeats,
)
from routerinterp.fidelity.numerical_policy import POLICY_ID, locked_policy_dict
from routerinterp.fidelity.prepare_behavioral_continuation import (
    build_behavioral_continuation_prepare_report,
)
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)

BEHAVIORAL_EVIDENCE_DIR = Path("execution_records/itr01_r3")
CHECKPOINT_VOLUME_SUBDIR = "itr01_r3_behavioral_checkpoints"

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

BEHAVIORAL_APP_NAME = "routerinterp-pytorch-l40s-itr01-r3-behavioral"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

BEHAVIORAL_SPEC = l40s_behavioral_spec()
BEHAVIORAL_KWARGS = function_kwargs_from_spec(BEHAVIORAL_SPEC)

_behavioral_runtime: dict[str, Any] | None = None


def reset_behavioral_runtime() -> None:
    global _behavioral_runtime
    _behavioral_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _evidence_dir() -> Path:
    path = repo_root() / BEHAVIORAL_EVIDENCE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_active_behavioral_auth(run_id: str = BEHAVIORAL_RUN_ID) -> None:
    records = load_approvals()
    matches = [
        r
        for r in records
        if r.task_id == BEHAVIORAL_TASK_ID and r.run_id == run_id
    ]
    if not matches:
        raise PreflightError(f"missing authorization for {BEHAVIORAL_TASK_ID}/{run_id}")
    if str(matches[0].status) != "active":
        raise PreflightError(
            f"authorization {run_id} status={matches[0].status!r} (need active)"
        )


def _authorization_status_snapshot(run_id: str = BEHAVIORAL_RUN_ID) -> str:
    records = load_approvals()
    matches = [
        r
        for r in records
        if r.task_id == BEHAVIORAL_TASK_ID and r.run_id == run_id
    ]
    if not matches:
        return "missing"
    return str(matches[0].status)


def validate_pre_gpu_dependencies() -> dict[str, Any]:
    """Hash-verify local inputs and archived coverage before any GPU allocation."""
    report = build_behavioral_continuation_prepare_report()
    # Re-tag for R3 without changing underlying validation logic.
    report = dict(report)
    report["task_id"] = "ITR-01-R3-behavioral-preflight"
    report["path_id"] = "C"
    report["scoring"] = "b1_per_choice"
    report["numerical_policy_id"] = POLICY_ID
    if not report.get("ok"):
        raise PreflightError(
            "ITR-01-R3 behavioral preflight failed; refusing GPU allocation: "
            f"deps={report.get('dependencies', {}).get('ok')}, "
            f"datasets={report.get('local_datasets', {}).get('ok')}, "
            f"coverage={report.get('archived_prediction_coverage', {}).get('ok')}, "
            f"tokenizer={report.get('tokenizer', {}).get('ok')}"
        )
    return report


def l40s_behavioral_path_c_job(git_commit_sha: str) -> dict[str, Any]:
    """Remote body: load checkpoint, lock path C, score B=1 carryover subset."""
    import modal as modal_mod
    import torch

    if not git_commit_sha:
        raise RuntimeError("execution Git SHA not provided to remote job")

    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)

    def _flush() -> None:
        volume.commit()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type != "cuda":
        raise RuntimeError("ITR-01-R3 behavioral remote requires CUDA")
    placement = validate_l40s_bf16_placement(device=device, dtype=dtype)

    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    model, load_meta = load_pretrained_shared_model(
        artifact, device=device, dtype=dtype
    )
    result = run_path_c_b1_carryover_scoring(
        model, device=device, enforce_locked_path=True
    )
    ckpt_root = Path(VOLUME_MOUNT) / CHECKPOINT_VOLUME_SUBDIR
    ckpt_root.mkdir(parents=True, exist_ok=True)
    items_path = ckpt_root / "item_results.jsonl"
    write_item_results_jsonl(result, items_path)
    _flush()

    slim = slim_carryover_result(result)
    payload = {
        **slim,
        "git_commit_sha": git_commit_sha,
        "load_meta": load_meta,
        "placement": placement,
        "volume_item_results": str(items_path),
        "volume_commit_observed": True,
        "function_qualname": l40s_behavioral_path_c_job.__qualname__,
        "retries": 0,
        "stop_on_gate_failure": True,
        "gate_failed": not bool(result.get("ok")),
    }
    if not result.get("ok"):
        # Archive failed gates; caller stops without retries / threshold relaxation.
        payload["status"] = "gate_failed"
    else:
        payload["status"] = "ok"
    _flush()
    return payload


def construct_behavioral_pipeline_locally() -> dict[str, Any]:
    reset_behavioral_runtime()
    plan = behavioral_cost_plan()
    watchdog = aggregate_watchdog_seconds(BEHAVIORAL_SPEC)
    monitor = monitored_launch_protocol()
    preflight = None
    preflight_error = None
    try:
        preflight = validate_pre_gpu_dependencies()
    except Exception as exc:  # noqa: BLE001
        preflight_error = f"{type(exc).__name__}: {exc}"
    return {
        "app_name": BEHAVIORAL_APP_NAME,
        "run_id": BEHAVIORAL_RUN_ID,
        "task_id": BEHAVIORAL_TASK_ID,
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "checkpoint_volume_subdir": CHECKPOINT_VOLUME_SUBDIR,
        "function_qualname": l40s_behavioral_path_c_job.__qualname__,
        "kwargs": dict(BEHAVIORAL_KWARGS),
        "resource_spec": BEHAVIORAL_SPEC.__dict__,
        "cost_plan": plan,
        "within_ceiling": plan["within_ceiling"],
        "aggregate_watchdog_seconds": watchdog,
        "monitor_protocol": monitor,
        "requires_detached_monitor_heartbeats": True,
        "requires_verified_termination": True,
        "durable_checkpoints": True,
        "numerical_policy": locked_policy_dict(),
        "preflight": preflight,
        "preflight_error": preflight_error,
        "authorization_status": _authorization_status_snapshot(),
        "authorized": False,
        "remote_execution": False,
        "paid_execution": False,
        "retries": 0,
        "no_automatic_retries": True,
        "no_stock_xllm_install": True,
        "no_differential_rerun": True,
        "no_T006": True,
        "no_threshold_relaxation": True,
        "source_attach_modules": list(ATTACHED_SOURCE_MODULES),
        "modal_sdk_available": modal is not None,
        "ok": bool(plan["within_ceiling"]) and preflight_error is None,
    }


def consume_behavioral_authorization(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> tuple[ResourceSpec, float]:
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    require_active_behavioral_auth(authorization.run_id)
    _ = assert_live_workspace()
    # Dependencies must already be green before consume.
    validate_pre_gpu_dependencies()
    spec = requested_spec or BEHAVIORAL_SPEC
    if spec != BEHAVIORAL_SPEC:
        raise PreflightError(
            f"requested_spec {spec!r} != authorized BEHAVIORAL_SPEC"
        )
    if authorization.task_id != BEHAVIORAL_TASK_ID:
        raise PreflightError(
            f"task_id {authorization.task_id!r} != {BEHAVIORAL_TASK_ID}"
        )
    if authorization.run_id != BEHAVIORAL_RUN_ID:
        raise PreflightError(
            f"run_id {authorization.run_id!r} != {BEHAVIORAL_RUN_ID}"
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
                f"estimated ${amount:.6f} exceeds behavioral ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        ledger.consume(record, amount)
    return spec, amount


def get_behavioral_runtime(
    *,
    image_id: str | None = PINNED_IMAGE_ID,
) -> dict[str, Any]:
    global _behavioral_runtime
    if _behavioral_runtime is not None:
        return _behavioral_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    require_active_behavioral_auth()
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        # Build steps before any add_local_* (Modal forbids pip after local mounts
        # unless copy=True).
        image = image.pip_install("pyarrow")
        image = attach_current_source_to_existing_image(image)
        # Stage hash-verified local normalized JSONL + acquisition meta at the
        # exact cache paths acquire_* expects (avoid Hub re-download / pyarrow).
        from routerinterp.fidelity.datasets import (
            ARC_EASY_HF_REVISION,
            HELLASWAG_HF_REVISION,
            acquire_arc_easy,
            acquire_hellaswag,
            dataset_cache_root,
        )

        hs = acquire_hellaswag()
        arc = acquire_arc_easy()
        _ = (hs, arc)
        local_root = dataset_cache_root()
        hs_local = local_root / "hellaswag" / HELLASWAG_HF_REVISION
        arc_local = local_root / "arc_easy" / ARC_EASY_HF_REVISION
        remote_ds = "/root/.cache/routerinterp/datasets"
        for fname in ("validation_normalized.jsonl", "acquisition.json"):
            local = hs_local / fname
            if local.is_file():
                image = image.add_local_file(
                    str(local),
                    remote_path=(
                        f"{remote_ds}/hellaswag/{HELLASWAG_HF_REVISION}/{fname}"
                    ),
                )
        for fname in ("test_normalized.jsonl", "acquisition.json"):
            local = arc_local / fname
            if local.is_file():
                image = image.add_local_file(
                    str(local),
                    remote_path=(
                        f"{remote_ds}/arc_easy/{ARC_EASY_HF_REVISION}/{fname}"
                    ),
                )
        archive = repo_root() / "execution_records" / "t005s2j"
        if archive.is_dir():
            # Mount beside the packaged source tree AND at /root for path fallbacks.
            image = image.add_local_dir(
                str(archive),
                remote_path="/opt/routerinterp/execution_records/t005s2j",
            )
            image = image.add_local_dir(
                str(archive), remote_path="/root/execution_records/t005s2j"
            )
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    app = modal.App(name=BEHAVIORAL_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **BEHAVIORAL_KWARGS,
    )(l40s_behavioral_path_c_job)
    _behavioral_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "models_volume": volume,
        "job": registered,
        "function_qualname": l40s_behavioral_path_c_job.__qualname__,
        "kwargs": dict(BEHAVIORAL_KWARGS),
        "resource_spec": BEHAVIORAL_SPEC.__dict__,
    }
    return _behavioral_runtime


def _stop_fn(app: Any, *, app_id: str | None) -> dict[str, Any]:
    if app is not None:
        return stop_and_verify_app(app)
    if app_id:
        return stop_and_verify_by_app_id(app_id)
    return pre_app_id_timeout_result(reason="behavioral_no_app_id")


def execute_l40s_behavioral_path_c(
    authorization: Authorization | None = None,
) -> dict[str, Any]:
    """Detached behavioral-only launch with auth consume, monitor, termination."""
    if authorization is None:
        raise PreflightError(
            "ITR-01-R3 behavioral execution refused: authorization missing"
        )
    require_active_behavioral_auth(authorization.run_id)
    assert_checkpoint_acquired()
    # Explicit pre-GPU validation (also re-run inside consume).
    preflight = validate_pre_gpu_dependencies()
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
    write_json(evidence / "preflight.json", preflight)
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    remote_result: dict[str, Any] | None = None
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(BEHAVIORAL_SPEC),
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
            "itr01_r3_behavioral_inflight.json",
            {
                "status": "inflight",
                "operation": "path_c_b1_behavioral_carryover",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "numerical_policy_id": POLICY_ID,
            },
        )
        spec, estimated = consume_behavioral_authorization(authorization)
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_behavioral_runtime()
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
            remote_result = runtime["job"].remote(git_commit_sha=git_sha)
            promote_execution_record(
                "itr01_r3_behavioral_raw.json",
                {
                    "status": "raw_archived",
                    "run_id": authorization.run_id,
                    "git_commit_sha": git_sha,
                    "app_id": app_holder.get("app_id"),
                    "raw": remote_result,
                },
            )
            write_json(evidence / "raw_behavioral.json", remote_result or {})
            write_json(
                evidence / "carryover_gates.json",
                (remote_result or {}).get("archived_vs_path_c_b1") or {},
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
                raise PreflightError(f"verified termination gate failed: {term!r}")
            watchdog.mark_stage("termination_verified", detail=str(term.get("state")))
            gate_ok = bool((remote_result or {}).get("ok"))
            payload = {
                "status": "ok" if gate_ok else "gate_failed_archived",
                "operation": "path_c_b1_behavioral_carryover",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "estimated_cost_usd": estimated,
                "ledger_consumed_usd": estimated,
                "ledger_vs_billed_note": (
                    "Ledger consumption records the preflight authorization "
                    "estimate at launch; Modal workspace billing statements "
                    "remain the authoritative actual billed expenditure."
                ),
                "workspace_id": WORKSPACE_ID,
                "app_id": app_holder.get("app_id"),
                "image_id": runtime.get("image_id"),
                "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
                "watchdog_stages": list(watchdog.stages),
                "monitor_launch": monitor_meta,
                "monitor_heartbeats": heartbeat,
                "termination_evidence": stop_evidence,
                "termination_verification": term,
                "result": remote_result,
                "ok_scientific": gate_ok,
                "stop_on_gate_failure": True,
                "no_automatic_retries": True,
                "no_threshold_relaxation": True,
                "no_stock_xllm_install": True,
                "no_differential_rerun": True,
                "no_T006": True,
                "raw_archived": True,
                "ok": gate_ok and bool(term.get("ok")),
            }
            promote_execution_record("itr01_r3_behavioral_result.json", payload)
            write_json(evidence / "execute_result.json", payload)
            if not gate_ok:
                # Authorized stop condition: archive and halt; no retries.
                write_json(evidence / "gate_failure.json", payload)
            return payload
    except BaseException as exc:
        failure = {
            "status": "failed",
            "operation": "path_c_b1_behavioral_carryover",
            "run_id": authorization.run_id,
            "git_commit_sha": git_sha,
            "app_id": app_holder.get("app_id"),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "no_automatic_retries": True,
            "ok": False,
        }
        promote_execution_record("itr01_r3_behavioral_failure.json", failure)
        write_json(evidence / "failure.json", failure)
        raise
    finally:
        try:
            stop_numerical_monitor(final_dir)
        except Exception:  # noqa: BLE001
            pass
        try:
            poller.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            watchdog.stop()
        except Exception:  # noqa: BLE001
            pass
        if app_holder.get("app") is not None or app_holder.get("app_id"):
            try:
                _stop_fn(app_holder.get("app"), app_id=app_holder.get("app_id"))
            except Exception:  # noqa: BLE001
                pass


def write_prepare_report(out_dir: Path | None = None) -> dict[str, Any]:
    out = out_dir or _evidence_dir()
    out.mkdir(parents=True, exist_ok=True)
    report = construct_behavioral_pipeline_locally()
    write_json(out / "modal_detached_prepare.json", report)
    return report
