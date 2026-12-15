"""ITR-01-R4: CPU preflight then Path-C full HS + ARC-Easy paired revalidation.

Campaign ≤$10. Detached L40S sequential orchestrator. No retries / stock / T006.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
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
from routerinterp.fidelity.behavioral_r4_estimate import (
    CPU_PREFLIGHT_RUN_ID,
    GPU_RUN_ID,
    ORCHESTRATOR_TIMEOUT_SECONDS,
    PINNED_IMAGE_ID,
    TASK_ID,
    campaign_cost_plan,
    cpu_preflight_cost_plan,
    cpu_preflight_spec,
    gpu_full_behavioral_cost_plan,
    l40s_full_behavioral_spec,
)
from routerinterp.fidelity.behavioral_r4_job import (
    CHECKPOINT_VOLUME_SUBDIR,
    r4_checkpoint_root,
    run_arc_easy_paired_path_c,
    run_hellaswag_path_c,
)
from routerinterp.fidelity.behavioral_r4_preflight import (
    build_cpu_preflight_report,
    finalize_preflight_report,
)
from routerinterp.fidelity.calibration_runtime import (
    ATTACHED_SOURCE_MODULES,
    attach_current_source_to_existing_image,
    verify_local_imports,
    write_json,
)
from routerinterp.fidelity.dataset_hash_verify import (
    archived_acquisition_hashes,
    verify_datasets_against_archive,
)
from routerinterp.fidelity.full_sweep_data import (
    FULL_SWEEP_DATA_REMOTE_DIR,
    attach_full_sweep_data_to_image,
    default_staging_dir,
    load_attached_full_sweep_paths,
    stage_full_sweep_datasets,
)
from routerinterp.fidelity.full_sweep_job import load_items_from_normalized_jsonl
from routerinterp.fidelity.monitored_launch import (
    monitored_launch_protocol,
    verify_termination_evidence,
)
from routerinterp.fidelity.numerical_policy import POLICY_ID, locked_policy_dict
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)

EVIDENCE_DIR = Path("execution_records/itr01_r4")
STATUS_VOLUME_SUBDIR = f"{CHECKPOINT_VOLUME_SUBDIR}/status"

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

CPU_APP_NAME = "routerinterp-cpu-itr01-r4-preflight"
GPU_APP_NAME = "routerinterp-pytorch-l40s-itr01-r4-full-behavioral"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

CPU_SPEC = cpu_preflight_spec()
CPU_KWARGS = function_kwargs_from_spec(CPU_SPEC)
GPU_SPEC = l40s_full_behavioral_spec()
GPU_KWARGS = function_kwargs_from_spec(GPU_SPEC)

_cpu_runtime: dict[str, Any] | None = None
_gpu_runtime: dict[str, Any] | None = None


def reset_r4_runtime() -> None:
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
        r for r in load_approvals() if r.task_id == TASK_ID and r.run_id == run_id
    ]
    if not matches:
        raise PreflightError(f"missing authorization for {TASK_ID}/{run_id}")
    if str(matches[0].status) != "active":
        raise PreflightError(
            f"authorization {run_id} status={matches[0].status!r} (need active)"
        )


def _status_root(volume_mount: str | Path = VOLUME_MOUNT) -> Path:
    path = Path(volume_mount) / STATUS_VOLUME_SUBDIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_status(
    name: str,
    payload: dict[str, Any],
    *,
    volume_mount: str = VOLUME_MOUNT,
) -> Path:
    path = _status_root(volume_mount) / name
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def _remote_volume_flush(*, raise_on_error: bool = True) -> dict[str, Any]:
    if modal is None:
        detail = {"ok": False, "error": "modal_sdk_missing"}
        if raise_on_error:
            raise RuntimeError("volume commit failed: modal SDK missing")
        return detail
    started = time.time()
    try:
        modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False).commit()
        return {
            "ok": True,
            "elapsed_seconds": time.time() - started,
            "volume": MODELS_VOLUME,
        }
    except Exception as exc:  # noqa: BLE001
        detail = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_seconds": time.time() - started,
            "volume": MODELS_VOLUME,
        }
        if raise_on_error:
            raise RuntimeError(f"volume commit failed: {detail}") from exc
        return detail


def _validate_remote_git_sha(expected_git_sha: str) -> str:
    expected = str(expected_git_sha).strip()
    if len(expected) < 40:
        raise RuntimeError(f"expected_git_sha must be full SHA; got {expected!r}")
    env_sha = os.environ.get("ROUTERINTERP_GIT_SHA", "").strip()
    if env_sha and env_sha != expected:
        raise RuntimeError(
            f"ROUTERINTERP_GIT_SHA {env_sha!r} != expected {expected!r}"
        )
    os.environ["ROUTERINTERP_GIT_SHA"] = expected
    return expected


def _require_l40s_bf16_placement() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable before scoring")
    device_name = torch.cuda.get_device_name(0)
    placement = {
        "device_name": device_name,
        "dtype": "torch.bfloat16",
        "l40s": "L40S" in device_name.upper(),
        "bf16": True,
        "cuda_available": True,
        "validated_before_scoring": True,
    }
    if not placement["l40s"]:
        raise RuntimeError(f"L40S required before scoring; got {device_name!r}")
    return placement


def _verify_dataset_digest(kind: str, digest: str, archived: dict[str, Any]) -> None:
    if kind == "hellaswag":
        expected = archived["hellaswag_normalized_sha256"]
    else:
        expected = archived["arc_easy_normalized_sha256"]
    if digest != expected:
        raise RuntimeError(f"{kind} dataset digest {digest} != archived {expected}")


def cpu_preflight_remote_job(git_commit_sha: str) -> dict[str, Any]:
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    # Remote image carries attached full-sweep corpora; do not Hub re-acquire.
    report = finalize_preflight_report(
        build_cpu_preflight_report(
            require_cuda_torch_pin=False,
            stage_datasets=False,
            use_attached_full_sweep=True,
        )
    )
    report["git_commit_sha"] = git_commit_sha
    report["function_qualname"] = cpu_preflight_remote_job.__qualname__
    report["gpu_allocated"] = False
    report["status"] = "ok" if report.get("ok") else "preflight_failed"
    return report


def path_c_full_behavioral_orchestrator(expected_git_sha: str) -> dict[str, Any]:
    """Single L40S: enforce Path-C, score full HS then full ARC paired."""
    import torch

    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.runtime.load import load_huginn_from_artifact
    from routerinterp.runtime.tokenizer import load_checkpoint_tokenizer

    sha = _validate_remote_git_sha(expected_git_sha)
    started = datetime.now(UTC).isoformat()
    _write_status(
        "orchestrator_inflight.json",
        {
            "status": "inflight",
            "phase": "hellaswag_full",
            "git_commit_sha": sha,
            "policy_id": POLICY_ID,
            "started_at_utc": started,
            "execution_mode": "single_l40s_sequential_path_c",
        },
    )
    _remote_volume_flush()

    imports = verify_local_imports()
    if not imports["ok"]:
        payload = {
            "status": "failed",
            "reason": "remote_import_unavailable",
            "import_report": imports,
        }
        _write_status("orchestrator_failure.json", payload)
        _remote_volume_flush()
        return payload

    host_pre = finalize_preflight_report(
        build_cpu_preflight_report(
            require_cuda_torch_pin=True,
            stage_datasets=False,
            use_attached_full_sweep=True,
        )
    )
    if not host_pre.get("ok"):
        payload = {
            "status": "failed",
            "reason": "gpu_host_preflight_failed",
            "host_preflight": host_pre,
        }
        _write_status("orchestrator_failure.json", payload)
        _remote_volume_flush()
        return payload

    placement = _require_l40s_bf16_placement()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    pins = load_huginn_pins()
    verify_local_checkpoint(artifact, pins)
    model, meta = load_huginn_from_artifact(artifact, device=device, dtype=dtype)
    loaded_manifest = (meta or {}).get("manifest_sha256")
    if loaded_manifest != pins.manifest_sha256:
        raise RuntimeError(
            f"checkpoint manifest_sha256 {loaded_manifest!r} != "
            f"pinned {pins.manifest_sha256!r}"
        )
    tokenizer = load_checkpoint_tokenizer(artifact)
    attached = load_attached_full_sweep_paths(FULL_SWEEP_DATA_REMOTE_DIR)
    archived = archived_acquisition_hashes()

    commits: list[dict[str, Any]] = []

    def _flush() -> None:
        commits.append(_remote_volume_flush(raise_on_error=True))

    # --- HellaSwag full ---
    hs_items, hs_digest = load_items_from_normalized_jsonl(
        attached["hellaswag_jsonl"], kind="hellaswag"
    )
    _verify_dataset_digest("hellaswag", hs_digest, archived)
    if hs_digest != attached["manifest"]["hellaswag"]["normalized_sha256"]:
        raise RuntimeError("attached HellaSwag manifest digest mismatch")
    hs_ckpt = r4_checkpoint_root(VOLUME_MOUNT, benchmark="hellaswag_full")
    hs_scored = run_hellaswag_path_c(
        model,
        tokenizer=tokenizer,
        items=hs_items,
        checkpoint_root=hs_ckpt,
        dataset_sha256=hs_digest,
        git_commit_sha=sha,
        device=device,
        on_durable_flush=_flush,
        run_id=GPU_RUN_ID,
    )
    hs_payload = {
        "status": "ok",
        "benchmark": "hellaswag_full",
        "git_commit_sha": sha,
        "result": hs_scored,
        "behavioral_acceptance": hs_scored["behavioral_acceptance"],
        "behavioral_thresholds_passed": hs_scored["behavioral_thresholds_passed"],
        "placement": placement,
        "load_meta": meta if isinstance(meta, dict) else {"meta": meta},
        "dataset_sha256": hs_digest,
        "checkpoint_root": str(hs_ckpt),
        "policy_id": POLICY_ID,
    }
    _write_status("hellaswag_complete.json", hs_payload)
    hs_slim = {
        k: v for k, v in hs_payload.items() if k != "result"
    }
    hs_slim["acc"] = hs_scored.get("acc")
    hs_slim["n"] = hs_scored.get("n")
    hs_slim["coverage"] = hs_scored.get("coverage")
    hs_slim["wilson_ci_95"] = hs_scored.get("wilson_ci_95")
    hs_slim["behavioral_acceptance"] = hs_scored.get("behavioral_acceptance")
    _write_status("hellaswag_complete_slim.json", hs_slim)
    _flush()

    _write_status(
        "orchestrator_inflight.json",
        {
            "status": "inflight",
            "phase": "arc_easy_paired_full",
            "git_commit_sha": sha,
            "hellaswag_behavioral_ok": hs_scored.get("behavioral_thresholds_passed"),
            "updated_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    _flush()

    # --- ARC-Easy paired full ---
    arc_items, arc_digest = load_items_from_normalized_jsonl(
        attached["arc_easy_jsonl"], kind="arc_easy"
    )
    _verify_dataset_digest("arc_easy", arc_digest, archived)
    if arc_digest != attached["manifest"]["arc_easy"]["normalized_sha256"]:
        raise RuntimeError("attached ARC manifest digest mismatch")
    arc_ckpt = r4_checkpoint_root(VOLUME_MOUNT, benchmark="arc_easy_paired_full")
    arc_scored = run_arc_easy_paired_path_c(
        model,
        tokenizer=tokenizer,
        items=arc_items,
        checkpoint_root=arc_ckpt,
        dataset_sha256=arc_digest,
        git_commit_sha=sha,
        device=device,
        on_durable_flush=_flush,
        run_id=GPU_RUN_ID,
    )
    arc_payload = {
        "status": "ok",
        "benchmark": "arc_easy_paired_full",
        "git_commit_sha": sha,
        "result": arc_scored,
        "behavioral_acceptance": arc_scored["behavioral_acceptance"],
        "behavioral_thresholds_passed": arc_scored["behavioral_thresholds_passed"],
        "placement": placement,
        "dataset_sha256": arc_digest,
        "checkpoint_root": str(arc_ckpt),
        "policy_id": POLICY_ID,
    }
    _write_status("arc_easy_complete.json", arc_payload)
    arc_slim = {k: v for k, v in arc_payload.items() if k != "result"}
    arc_slim["delta_pp"] = arc_scored.get("delta_pp")
    arc_slim["coverage"] = arc_scored.get("coverage")
    arc_slim["paired_item_alignment_ok"] = arc_scored.get("paired_item_alignment_ok")
    arc_slim["baseline_acc"] = (arc_scored.get("baseline") or {}).get("acc")
    arc_slim["frozen_acc"] = (arc_scored.get("frozen") or {}).get("acc")
    arc_slim["paired_statistics"] = arc_scored.get("paired_statistics")
    arc_slim["baseline_wilson_ci_95"] = arc_scored.get("baseline_wilson_ci_95")
    arc_slim["frozen_wilson_ci_95"] = arc_scored.get("frozen_wilson_ci_95")
    arc_slim["behavioral_acceptance"] = arc_scored.get("behavioral_acceptance")
    _write_status("arc_easy_complete_slim.json", arc_slim)
    _flush()

    finished = datetime.now(UTC).isoformat()
    scientific_ok = bool(hs_scored.get("behavioral_thresholds_passed")) and bool(
        arc_scored.get("behavioral_thresholds_passed")
    )
    summary = {
        "status": "ok" if scientific_ok else "gate_failed",
        "task_id": TASK_ID,
        "run_id": GPU_RUN_ID,
        "git_commit_sha": sha,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "policy_id": POLICY_ID,
        "numerical_policy": locked_policy_dict(),
        "placement": placement,
        "host_preflight_ok": True,
        "checkpoint_provenance": {
            "pinned_manifest_sha256": pins.manifest_sha256,
            "loaded_manifest_sha256": loaded_manifest,
            "match": loaded_manifest == pins.manifest_sha256,
        },
        "volume_commits": {
            "n": len(commits),
            "all_ok": all(c.get("ok") for c in commits),
        },
        "hellaswag": hs_slim,
        "arc_easy": arc_slim,
        "behavioral": {
            "hellaswag_ok": bool(hs_scored.get("behavioral_thresholds_passed")),
            "arc_easy_ok": bool(arc_scored.get("behavioral_thresholds_passed")),
            "thresholds_relaxed": False,
            "ok": scientific_ok,
        },
        "ok_scientific": scientific_ok,
        "stop_on_gate_failure": True,
        "preserve_raw_on_failure": True,
        "sequential": True,
        "detached_capable": True,
        "retries": 0,
        "no_T006": True,
        "no_automatic_retries": True,
        "no_threshold_relaxation": True,
        "no_stock_xllm_install": True,
        "function_qualname": path_c_full_behavioral_orchestrator.__qualname__,
        "ok": scientific_ok,
    }
    _write_status("orchestrator_complete_slim.json", summary)
    _flush()
    return summary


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


def _stage_cpu_image() -> Any:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    image = modal.Image.from_id(PINNED_IMAGE_ID)
    image = image.pip_install("pyarrow")
    image = attach_current_source_to_existing_image(image)
    staged = stage_full_sweep_datasets(
        dest=repo_root() / "execution_records" / "itr01_r4" / "full_sweep_data"
    )
    image = attach_full_sweep_data_to_image(image, staged["staging_dir"])
    return image


def get_cpu_runtime() -> dict[str, Any]:
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    require_active_auth(CPU_PREFLIGHT_RUN_ID)
    image = _stage_cpu_image()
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
    image = modal.Image.from_id(PINNED_IMAGE_ID)
    image = image.pip_install("pyarrow")
    image = attach_current_source_to_existing_image(image)
    staged = stage_full_sweep_datasets(
        dest=repo_root() / "execution_records" / "itr01_r4" / "full_sweep_data"
    )
    image = attach_full_sweep_data_to_image(image, staged["staging_dir"])
    app = modal.App(name=GPU_APP_NAME)
    orch_kwargs = dict(GPU_KWARGS)
    orch_kwargs["timeout"] = int(ORCHESTRATOR_TIMEOUT_SECONDS)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **orch_kwargs,
    )(path_c_full_behavioral_orchestrator)
    _gpu_runtime = {
        "app": app,
        "image": image,
        "image_id": PINNED_IMAGE_ID,
        "models_volume": volume,
        "orchestrator": registered,
        "kwargs": orch_kwargs,
        "resource_spec": GPU_SPEC.__dict__,
        "full_sweep_data": staged,
    }
    return _gpu_runtime


def _stop_fn(app: Any, *, app_id: str | None) -> dict[str, Any]:
    if app is not None:
        return stop_and_verify_app(app)
    if app_id:
        return stop_and_verify_by_app_id(app_id)
    return pre_app_id_timeout_result(reason="r4_no_app_id")


def execute_cpu_preflight(authorization: Authorization | None = None) -> dict[str, Any]:
    if authorization is None:
        raise PreflightError("CPU preflight refused: authorization missing")
    require_active_auth(authorization.run_id)
    campaign = campaign_cost_plan()
    if campaign.get("requires_expenditure_approval"):
        raise PreflightError(
            "projected campaign cost exceeds $10; stop for expenditure approval"
        )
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
                "campaign": campaign,
                "result": remote,
                "ok": bool(remote.get("ok")),
                "gpu_allocated": False,
                "no_automatic_retries": True,
            }
            write_json(evidence / "cpu_preflight_result.json", payload)
            promote_execution_record("itr01_r4_cpu_preflight_result.json", payload)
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
        promote_execution_record("itr01_r4_cpu_preflight_failure.json", failure)
        raise
    finally:
        if app_holder.get("app") is not None or app_holder.get("app_id"):
            try:
                _stop_fn(app_holder.get("app"), app_id=app_holder.get("app_id"))
            except Exception:  # noqa: BLE001
                pass


def reconnect_commands(app_id: str, function_call_id: str) -> dict[str, str]:
    return {
        "function_call_get": (
            "python -c \"from modal.functions import FunctionCall; "
            f"r=FunctionCall.from_id({function_call_id!r}).get(timeout=0); "
            "print(r if r is not None else 'pending')\""
        ),
        "function_call_wait": (
            "python -c \"from modal.functions import FunctionCall; "
            f"print(FunctionCall.from_id({function_call_id!r}).get())\""
        ),
        "modal_app_list": "modal app list",
        "modal_app_logs": f"modal app logs {app_id}",
        "volume_status_hint": (
            f"Status JSON under volume {MODELS_VOLUME}:/{STATUS_VOLUME_SUBDIR}/"
        ),
    }


def launch_detached_full_behavioral(
    authorization: Authorization | None = None,
    *,
    require_cpu_preflight_ok: bool = True,
) -> dict[str, Any]:
    if authorization is None:
        raise PreflightError("GPU behavioral refused: authorization missing")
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
    campaign = campaign_cost_plan()
    if campaign.get("requires_expenditure_approval"):
        raise PreflightError(
            "projected campaign cost exceeds $10; stop for expenditure approval"
        )
    require_active_auth(authorization.run_id)
    assert_checkpoint_acquired()
    datasets = verify_datasets_against_archive()
    if not datasets.get("ok"):
        raise PreflightError(f"dataset hash verification failed: {datasets!r}")
    git_sha = _git_sha()
    spec, estimated = consume_auth(
        authorization, run_id=GPU_RUN_ID, spec=GPU_SPEC
    )
    runtime = get_gpu_runtime()
    app = runtime["app"]
    volume = runtime["models_volume"]
    volume.hydrate()
    volume.info()
    with app.run(detach=True):
        app_id = str(getattr(app, "app_id", "") or "")
        if not is_modal_app_id(app_id):
            raise RuntimeError(f"missing Modal app_id after detach: {app_id!r}")
        call = runtime["orchestrator"].spawn(git_sha)
        call_id = str(call.object_id)
        launch = {
            "status": "detached_running",
            "task_id": TASK_ID,
            "run_id": authorization.run_id,
            "app_id": app_id,
            "app_name": GPU_APP_NAME,
            "function_call_id": call_id,
            "git_commit_sha": git_sha,
            "detached": True,
            "estimated_cost_usd": estimated,
            "ledger_consumed_usd": estimated,
            "ledger_vs_billed_note": (
                "Ledger consumption is the preflight authorization estimate; "
                "Modal billing statements are authoritative for billed spend."
            ),
            "resource_spec": spec.__dict__,
            "image_id": runtime.get("image_id"),
            "policy_id": POLICY_ID,
            "dataset_hash_verification": datasets,
            "campaign": campaign,
            "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
            "reconnect": reconnect_commands(app_id, call_id),
            "volume_status_dir": f"{MODELS_VOLUME}:/{STATUS_VOLUME_SUBDIR}",
            "volume_checkpoint_subdir": CHECKPOINT_VOLUME_SUBDIR,
            "launched_at_utc": datetime.now(UTC).isoformat(),
            "no_automatic_retries": True,
            "no_threshold_relaxation": True,
            "no_stock_xllm_install": True,
            "no_T006": True,
        }
        write_runtime_record("itr01_r4_detached_launch.json", launch)
        promote_execution_record("itr01_r4_detached_launch.json", launch)
        write_json(evidence / "detached_launch.json", launch)
        write_json(evidence / "reconnect_commands.json", launch["reconnect"])
    return launch


def poll_function_call(
    function_call_id: str,
    *,
    timeout_seconds: float | None = None,
) -> Any:
    from modal.functions import FunctionCall

    return FunctionCall.from_id(function_call_id).get(timeout=timeout_seconds)


def finalize_detached_run(
    *,
    app_id: str,
    function_call_id: str,
    poll_timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Wait for orchestrator result, verify termination, archive slim evidence."""
    evidence = _evidence_dir()
    result = poll_function_call(
        function_call_id, timeout_seconds=poll_timeout_seconds
    )
    write_json(evidence / "orchestrator_result_slim.json", result or {})
    stop_evidence = stop_and_verify_by_app_id(app_id)
    # Allow brief STOPPING → STOPPED lag.
    if not (
        stop_evidence.get("verified") or stop_evidence.get("terminal_verified")
    ):
        time.sleep(5.0)
        stop_evidence = stop_and_verify_by_app_id(app_id)
    term = verify_termination_evidence(
        {
            **(stop_evidence or {}),
            "app_id": app_id,
            "evidence_app_id": (stop_evidence or {}).get("app_id") or app_id,
            "verified": bool(
                (stop_evidence or {}).get("verified")
                or (stop_evidence or {}).get("terminal_verified")
            ),
            "state": (stop_evidence or {}).get("state")
            or (stop_evidence or {}).get("status"),
        }
    )
    # Post-check via modal app list if inline poll missed STOPPED.
    if not term.get("ok"):
        term = {
            **term,
            "postcheck_note": (
                "Inline stop poll incomplete; caller must confirm via "
                "modal app list before closing the campaign."
            ),
        }
    scientific_ok = bool(
        (result or {}).get("ok_scientific") or (result or {}).get("ok")
    )
    gates = (result or {}).get("behavioral") or {}
    payload = {
        "status": "ok" if scientific_ok and term.get("ok") else "gate_or_termination",
        "operation": "path_c_full_behavioral_revalidation",
        "run_id": GPU_RUN_ID,
        "app_id": app_id,
        "function_call_id": function_call_id,
        "result": result,
        "termination_evidence": stop_evidence,
        "termination_verification": term,
        "ok_scientific": scientific_ok,
        "behavioral_gates": gates,
        "stop_on_gate_failure": True,
        "no_automatic_retries": True,
        "no_threshold_relaxation": True,
        "no_stock_xllm_install": True,
        "no_T006": True,
        "ok": scientific_ok and bool(term.get("ok")),
    }
    write_json(evidence / "execute_result.json", payload)
    write_json(
        evidence / "acceptance_checks.json",
        {
            "hellaswag_behavioral": (result or {}).get("hellaswag", {}).get(
                "behavioral_acceptance"
            ),
            "arc_easy_behavioral": (result or {}).get("arc_easy", {}).get(
                "behavioral_acceptance"
            ),
            "ok": scientific_ok,
            "termination": term,
        },
    )
    if not scientific_ok:
        write_json(evidence / "gate_failure.json", payload)
    promote_execution_record("itr01_r4_behavioral_result.json", payload)
    return payload


def construct_pipeline_locally() -> dict[str, Any]:
    reset_r4_runtime()
    campaign = campaign_cost_plan()
    local_pre = finalize_preflight_report(
        build_cpu_preflight_report(stage_datasets=True)
    )
    return {
        "task_id": TASK_ID,
        "cpu_app_name": CPU_APP_NAME,
        "gpu_app_name": GPU_APP_NAME,
        "existing_image_id": PINNED_IMAGE_ID,
        "campaign": campaign,
        "cpu_preflight_plan": cpu_preflight_cost_plan(),
        "gpu_plan": gpu_full_behavioral_cost_plan(),
        "local_cpu_preflight": {
            "ok": local_pre.get("ok"),
            "report_sha256": local_pre.get("report_sha256"),
        },
        "monitor_protocol": monitored_launch_protocol(),
        "numerical_policy": locked_policy_dict(),
        "source_attach_modules": list(ATTACHED_SOURCE_MODULES),
        "staging_hint": str(default_staging_dir()),
        "requires_cpu_preflight_before_gpu": True,
        "requires_expenditure_approval": bool(
            campaign.get("requires_expenditure_approval")
        ),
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
