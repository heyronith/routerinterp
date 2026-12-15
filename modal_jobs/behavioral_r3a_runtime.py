"""ITR-01-R3-A: CPU remote preflight then Path-C B=1 behavioral carryover.

Additional ≤$3 campaign. CPU preflight must pass before any GPU allocation.
Incremental volume commits. No retries / stock install / T006.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import load_approvals, lookup_approval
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
    slim_carryover_result,
    write_item_results_jsonl,
)
from routerinterp.fidelity.behavioral_r3a_estimate import (
    CPU_PREFLIGHT_RUN_ID,
    GPU_RUN_ID,
    PINNED_IMAGE_ID,
    TASK_ID,
    campaign_cost_plan,
    cpu_preflight_cost_plan,
    cpu_preflight_spec,
    gpu_behavioral_cost_plan,
    l40s_behavioral_spec,
)
from routerinterp.fidelity.behavioral_r3a_job import (
    run_path_c_b1_carryover_checkpointed,
)
from routerinterp.fidelity.behavioral_r3a_preflight import (
    build_cpu_preflight_report,
    finalize_preflight_report,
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
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.pins import load_huginn_pins

EVIDENCE_DIR = Path("execution_records/itr01_r3a")
CHECKPOINT_VOLUME_SUBDIR = "itr01_r3a_behavioral_checkpoints"

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

CPU_APP_NAME = "routerinterp-cpu-itr01-r3a-preflight"
GPU_APP_NAME = "routerinterp-pytorch-l40s-itr01-r3a-behavioral"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

CPU_SPEC = cpu_preflight_spec()
CPU_KWARGS = function_kwargs_from_spec(CPU_SPEC)
GPU_SPEC = l40s_behavioral_spec()
GPU_KWARGS = function_kwargs_from_spec(GPU_SPEC)

_cpu_runtime: dict[str, Any] | None = None
_gpu_runtime: dict[str, Any] | None = None


def reset_r3a_runtime() -> None:
    global _cpu_runtime, _gpu_runtime
    _cpu_runtime = None
    _gpu_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _evidence_dir() -> Path:
    path = repo_root() / EVIDENCE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_active_auth(run_id: str) -> None:
    matches = [
        r
        for r in load_approvals()
        if r.task_id == TASK_ID and r.run_id == run_id
    ]
    if not matches:
        raise PreflightError(f"missing authorization for {TASK_ID}/{run_id}")
    if str(matches[0].status) != "active":
        raise PreflightError(
            f"authorization {run_id} status={matches[0].status!r} (need active)"
        )


def _stage_datasets_and_archives(image: Any) -> Any:
    from routerinterp.fidelity.datasets import (
        ARC_EASY_HF_REVISION,
        HELLASWAG_HF_REVISION,
        acquire_arc_easy,
        acquire_hellaswag,
        dataset_cache_root,
    )

    acquire_hellaswag()
    acquire_arc_easy()
    local_root = dataset_cache_root()
    hs_local = local_root / "hellaswag" / HELLASWAG_HF_REVISION
    arc_local = local_root / "arc_easy" / ARC_EASY_HF_REVISION
    remote_ds = "/root/.cache/routerinterp/datasets"
    for fname in ("validation_normalized.jsonl", "acquisition.json"):
        local = hs_local / fname
        if local.is_file():
            image = image.add_local_file(
                str(local),
                remote_path=f"{remote_ds}/hellaswag/{HELLASWAG_HF_REVISION}/{fname}",
            )
    for fname in ("test_normalized.jsonl", "acquisition.json"):
        local = arc_local / fname
        if local.is_file():
            image = image.add_local_file(
                str(local),
                remote_path=f"{remote_ds}/arc_easy/{ARC_EASY_HF_REVISION}/{fname}",
            )
    archive = repo_root() / "execution_records" / "t005s2j"
    if archive.is_dir():
        image = image.add_local_dir(
            str(archive),
            remote_path="/opt/routerinterp/execution_records/t005s2j",
        )
        image = image.add_local_dir(
            str(archive), remote_path="/root/execution_records/t005s2j"
        )
    return image


def _build_image(*, with_volume_mounts: bool = False) -> Any:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    image = modal.Image.from_id(PINNED_IMAGE_ID)
    image = image.pip_install("pyarrow")
    image = attach_current_source_to_existing_image(image)
    image = _stage_datasets_and_archives(image)
    return image


def cpu_preflight_remote_job(git_commit_sha: str) -> dict[str, Any]:
    """Remote CPU-only staged environment validation."""
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    report = finalize_preflight_report(
        build_cpu_preflight_report(require_cuda_torch_pin=False)
    )
    report["git_commit_sha"] = git_commit_sha
    report["function_qualname"] = cpu_preflight_remote_job.__qualname__
    report["gpu_allocated"] = False
    if not report.get("ok"):
        report["status"] = "preflight_failed"
    else:
        report["status"] = "ok"
    return report


def gpu_behavioral_remote_job(git_commit_sha: str) -> dict[str, Any]:
    """Remote L40S Path-C B=1 carryover with incremental volume commits."""
    import modal as modal_mod
    import torch

    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")

    # Re-validate staged env on the GPU worker before loading weights.
    pre = finalize_preflight_report(
        build_cpu_preflight_report(require_cuda_torch_pin=True)
    )
    if not pre.get("ok"):
        raise RuntimeError(f"GPU-host preflight failed: {pre}")

    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)

    def _flush() -> None:
        volume.commit()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type != "cuda":
        raise RuntimeError("ITR-01-R3-A behavioral remote requires CUDA")
    placement = validate_l40s_bf16_placement(device=device, dtype=dtype)

    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    model, load_meta = load_pretrained_shared_model(
        artifact, device=device, dtype=dtype
    )
    pins = load_huginn_pins()
    loaded_manifest = (load_meta or {}).get("manifest_sha256")
    if not loaded_manifest:
        raise RuntimeError("checkpoint load_meta missing manifest_sha256")
    if loaded_manifest != pins.manifest_sha256:
        raise RuntimeError(
            f"checkpoint manifest_sha256 {loaded_manifest!r} != "
            f"pinned {pins.manifest_sha256!r}"
        )

    ckpt_root = Path(VOLUME_MOUNT) / CHECKPOINT_VOLUME_SUBDIR
    ckpt_root.mkdir(parents=True, exist_ok=True)
    result = run_path_c_b1_carryover_checkpointed(
        model,
        device=device,
        checkpoint_root=ckpt_root,
        git_commit_sha=git_commit_sha,
        run_id=GPU_RUN_ID,
        on_durable_flush=_flush,
        enforce_locked_path=True,
        require_cuda_torch_pin=True,
    )
    items_path = ckpt_root / "item_results.jsonl"
    write_item_results_jsonl(result, items_path)
    _flush()
    slim = slim_carryover_result(result)
    payload = {
        **slim,
        "host_preflight": {
            k: pre[k]
            for k in (
                "ok",
                "torch",
                "datasets",
                "archived_predictions",
                "resolved_paths",
                "report_sha256",
            )
            if k in pre
        },
        "load_meta": load_meta,
        "placement": placement,
        "checkpoint_provenance": {
            "pinned_manifest_sha256": pins.manifest_sha256,
            "loaded_manifest_sha256": loaded_manifest,
            "hub_revision": pins.hub_revision,
            "checkpoint_id": pins.checkpoint_id,
            "match": loaded_manifest == pins.manifest_sha256,
        },
        "volume_checkpoint_root": str(ckpt_root),
        "volume_item_results": str(items_path),
        "volume_commit_observed": True,
        "function_qualname": gpu_behavioral_remote_job.__qualname__,
        "retries": 0,
        "gate_failed": not bool(result.get("ok")),
        "status": "ok" if result.get("ok") else "gate_failed",
        "locked_policy": locked_policy_dict(),
        "policy_id": POLICY_ID,
    }
    _flush()
    return payload


def consume_auth(
    authorization: Authorization,
    *,
    run_id: str,
    spec: ResourceSpec,
) -> tuple[ResourceSpec, float]:
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    require_active_auth(run_id)
    _ = assert_live_workspace()
    if authorization.task_id != TASK_ID:
        raise PreflightError(f"task_id {authorization.task_id!r} != {TASK_ID}")
    if authorization.run_id != run_id:
        raise PreflightError(f"run_id {authorization.run_id!r} != {run_id}")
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
                f"estimated ${amount:.6f} exceeds ceiling "
                f"${record.max_budget_usd:.6f}"
            )
        ledger.consume(record, amount)
    return spec, amount


def get_cpu_runtime() -> dict[str, Any]:
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    require_active_auth(CPU_PREFLIGHT_RUN_ID)
    image = _build_image()
    app = modal.App(name=CPU_APP_NAME)
    registered = app.function(image=image, **CPU_KWARGS)(cpu_preflight_remote_job)
    _cpu_runtime = {
        "app": app,
        "image": image,
        "job": registered,
        "kwargs": dict(CPU_KWARGS),
        "resource_spec": CPU_SPEC.__dict__,
    }
    return _cpu_runtime


def get_gpu_runtime() -> dict[str, Any]:
    global _gpu_runtime
    if _gpu_runtime is not None:
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    require_active_auth(GPU_RUN_ID)
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    image = _build_image(with_volume_mounts=True)
    app = modal.App(name=GPU_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **GPU_KWARGS,
    )(gpu_behavioral_remote_job)
    _gpu_runtime = {
        "app": app,
        "image": image,
        "image_id": PINNED_IMAGE_ID,
        "models_volume": volume,
        "job": registered,
        "kwargs": dict(GPU_KWARGS),
        "resource_spec": GPU_SPEC.__dict__,
    }
    return _gpu_runtime


def _stop_fn(app: Any, *, app_id: str | None) -> dict[str, Any]:
    if app is not None:
        return stop_and_verify_app(app)
    if app_id:
        return stop_and_verify_by_app_id(app_id)
    return pre_app_id_timeout_result(reason="r3a_no_app_id")


def execute_cpu_preflight(authorization: Authorization | None = None) -> dict[str, Any]:
    if authorization is None:
        raise PreflightError("CPU preflight refused: authorization missing")
    require_active_auth(authorization.run_id)
    git_sha = _git_sha()
    evidence = _evidence_dir()
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    try:
        spec, estimated = consume_auth(
            authorization, run_id=CPU_PREFLIGHT_RUN_ID, spec=CPU_SPEC
        )
        runtime = get_cpu_runtime()
        app = runtime["app"]
        app_holder["app"] = app
        with app.run():
            captured = getattr(app, "app_id", None)
            if captured:
                app_holder["app_id"] = str(captured)
            remote = runtime["job"].remote(git_commit_sha=git_sha)
            stop_evidence = _stop_fn(app, app_id=app_holder.get("app_id"))
            payload = {
                "status": remote.get("status"),
                "operation": "cpu_preflight",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "estimated_cost_usd": estimated,
                "app_id": app_holder.get("app_id"),
                "resource_spec": spec.__dict__,
                "termination_evidence": stop_evidence,
                "result": remote,
                "ok": bool(remote.get("ok")),
                "gpu_allocated": False,
                "no_automatic_retries": True,
            }
            write_json(evidence / "cpu_preflight_result.json", payload)
            promote_execution_record("itr01_r3a_cpu_preflight_result.json", payload)
            if not remote.get("ok"):
                write_json(evidence / "cpu_preflight_failure.json", payload)
            return payload
    except BaseException as exc:
        failure = {
            "status": "failed",
            "operation": "cpu_preflight",
            "run_id": authorization.run_id,
            "git_commit_sha": git_sha,
            "app_id": app_holder.get("app_id"),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "ok": False,
        }
        write_json(evidence / "cpu_preflight_failure.json", failure)
        promote_execution_record("itr01_r3a_cpu_preflight_failure.json", failure)
        raise
    finally:
        if app_holder.get("app") is not None or app_holder.get("app_id"):
            try:
                _stop_fn(app_holder.get("app"), app_id=app_holder.get("app_id"))
            except Exception:  # noqa: BLE001
                pass


def execute_gpu_behavioral(
    authorization: Authorization | None = None,
    *,
    require_cpu_preflight_ok: bool = True,
) -> dict[str, Any]:
    if authorization is None:
        raise PreflightError("GPU behavioral refused: authorization missing")
    # CPU remote preflight must pass before any auth consume / GPU allocation.
    evidence = _evidence_dir()
    if require_cpu_preflight_ok:
        pre_path = evidence / "cpu_preflight_result.json"
        if not pre_path.is_file():
            raise PreflightError(
                "CPU remote preflight result missing; refusing GPU allocation"
            )
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        if not pre.get("ok"):
            raise PreflightError(
                "CPU remote preflight failed; refusing GPU allocation"
            )
    require_active_auth(authorization.run_id)
    assert_checkpoint_acquired()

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
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(GPU_SPEC),
        stop_fn=lambda: _stop_fn(app_holder["app"], app_id=app_holder.get("app_id")),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        watchdog.mark_stage(
            "monitor_detached_started", detail=str(monitor_meta.get("pid"))
        )
        write_runtime_record(
            "itr01_r3a_behavioral_inflight.json",
            {
                "status": "inflight",
                "operation": "path_c_b1_behavioral_carryover",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "policy_id": POLICY_ID,
            },
        )
        spec, estimated = consume_auth(
            authorization, run_id=GPU_RUN_ID, spec=GPU_SPEC
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_gpu_runtime()
        app = runtime["app"]
        app_holder["app"] = app
        volume = runtime["models_volume"]
        volume.hydrate()
        volume.info()
        watchdog.mark_stage("volumes_hydrated")
        with app.run():
            captured = getattr(app, "app_id", None)
            if captured:
                app_holder["app_id"] = str(captured)
            heartbeat = wait_for_monitor_heartbeats(
                final_dir, min_heartbeats=1, timeout_seconds=60.0
            )
            if not heartbeat.get("ok"):
                raise PreflightError(f"monitor heartbeat gate failed: {heartbeat!r}")
            watchdog.mark_stage(
                "monitor_heartbeat_verified",
                detail=str(heartbeat.get("heartbeats")),
            )
            remote = runtime["job"].remote(git_commit_sha=git_sha)
            write_json(evidence / "raw_behavioral.json", remote or {})
            write_json(
                evidence / "carryover_gates.json",
                (remote or {}).get("archived_vs_path_c_b1") or {},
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
            gate_ok = bool((remote or {}).get("ok"))
            payload = {
                "status": "ok" if gate_ok else "gate_failed_archived",
                "operation": "path_c_b1_behavioral_carryover",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "estimated_cost_usd": estimated,
                "ledger_consumed_usd": estimated,
                "ledger_vs_billed_note": (
                    "Ledger consumption is the preflight authorization estimate; "
                    "Modal billing statements are authoritative for billed spend."
                ),
                "app_id": app_holder.get("app_id"),
                "image_id": runtime.get("image_id"),
                "watchdog_stages": list(watchdog.stages),
                "monitor_launch": monitor_meta,
                "monitor_heartbeats": heartbeat,
                "termination_evidence": stop_evidence,
                "termination_verification": term,
                "result": remote,
                "ok_scientific": gate_ok,
                "stop_on_gate_failure": True,
                "no_automatic_retries": True,
                "no_threshold_relaxation": True,
                "no_stock_xllm_install": True,
                "no_T006": True,
                "ok": gate_ok and bool(term.get("ok")),
            }
            write_json(evidence / "execute_result.json", payload)
            promote_execution_record("itr01_r3a_behavioral_result.json", payload)
            if not gate_ok:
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
            "ok": False,
            "no_automatic_retries": True,
        }
        write_json(evidence / "failure.json", failure)
        promote_execution_record("itr01_r3a_behavioral_failure.json", failure)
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


def construct_pipeline_locally() -> dict[str, Any]:
    reset_r3a_runtime()
    campaign = campaign_cost_plan()
    local_pre = finalize_preflight_report(build_cpu_preflight_report())
    return {
        "task_id": TASK_ID,
        "cpu_app_name": CPU_APP_NAME,
        "gpu_app_name": GPU_APP_NAME,
        "existing_image_id": PINNED_IMAGE_ID,
        "campaign": campaign,
        "cpu_preflight_plan": cpu_preflight_cost_plan(),
        "gpu_plan": gpu_behavioral_cost_plan(),
        "local_cpu_preflight": {
            "ok": local_pre.get("ok"),
            "report_sha256": local_pre.get("report_sha256"),
        },
        "monitor_protocol": monitored_launch_protocol(),
        "numerical_policy": locked_policy_dict(),
        "source_attach_modules": list(ATTACHED_SOURCE_MODULES),
        "requires_cpu_preflight_before_gpu": True,
        "no_automatic_retries": True,
        "no_T006": True,
        "modal_sdk_available": modal is not None,
        "ok": bool(campaign.get("ok")) and bool(local_pre.get("ok")),
    }


def write_prepare_report(out_dir: Path | None = None) -> dict[str, Any]:
    out = out_dir or _evidence_dir()
    out.mkdir(parents=True, exist_ok=True)
    report = construct_pipeline_locally()
    write_json(out / "modal_detached_prepare.json", report)
    write_json(out / "campaign_cost_plan.json", campaign_cost_plan())
    write_json(
        out / "local_cpu_preflight.json",
        finalize_preflight_report(build_cpu_preflight_report()),
    )
    return report
