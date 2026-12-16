"""T008: CPU preflight then genuinely detached L40S instrumentation validation.

T008-A-R1 is prepare-only ($0). Follows the R4 orchestrator pattern:
``app.run(detach=True)`` + ``Function.spawn`` + reconnect/finalize.
No sealed dataset, affect directions, H1–H3 tests, or T009.
"""

from __future__ import annotations

import json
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
from routerinterp.fidelity.calibration_runtime import (
    ATTACHED_SOURCE_MODULES,
    attach_current_source_to_existing_image,
)
from routerinterp.fidelity.differential_job import load_pretrained_shared_model
from routerinterp.fidelity.monitored_launch import (
    monitored_launch_protocol,
    verify_termination_evidence,
)
from routerinterp.fidelity.numerical_policy import POLICY_ID, locked_policy_dict
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.pins import load_huginn_pins
from routerinterp.validation.t008_estimate import (
    CPU_PREFLIGHT_RUN_ID,
    GPU_RUN_ID,
    ORCHESTRATOR_TIMEOUT_SECONDS,
    PINNED_IMAGE_ID,
    TASK_ID,
    campaign_cost_plan,
    cpu_preflight_spec,
    l40s_t008_spec,
)
from routerinterp.validation.t008_job import run_t008_validation_campaign, write_json
from routerinterp.validation.t008_preflight import (
    EXPECTED_CHECKPOINT_ID,
    EXPECTED_HUB_REVISION,
    EXPECTED_MANIFEST_SHA256,
    build_cpu_preflight_report,
    finalize_preflight_report,
)
from routerinterp.validation.t008_prepare import construct_execution_plan
from routerinterp.validation.t008_preregistration import statistical_preregistration
from routerinterp.validation.t008_prompts import build_prompt_catalog

EVIDENCE_DIR = Path("execution_records/t008")
STATUS_VOLUME_SUBDIR = "t008/status"
CHECKPOINT_VOLUME_SUBDIR = "t008/prompt_checkpoints"

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

CPU_APP_NAME = "routerinterp-cpu-t008-preflight"
GPU_APP_NAME = "routerinterp-pytorch-l40s-t008"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

CPU_SPEC = cpu_preflight_spec()
GPU_SPEC = l40s_t008_spec()
CPU_KWARGS = function_kwargs_from_spec(CPU_SPEC)
GPU_KWARGS = function_kwargs_from_spec(GPU_SPEC)

_cpu_runtime: dict[str, Any] | None = None
_gpu_runtime: dict[str, Any] | None = None


def reset_t008_runtime() -> None:
    global _cpu_runtime, _gpu_runtime
    _cpu_runtime = None
    _gpu_runtime = None


def _evidence_dir(root: Path | None = None) -> Path:
    path = (root or repo_root()) / EVIDENCE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def require_active_auth(run_id: str) -> None:
    matches = [
        r for r in load_approvals() if r.task_id == TASK_ID and r.run_id == run_id
    ]
    if len(matches) != 1:
        raise PreflightError(f"expected one approval for {TASK_ID}/{run_id}")
    from routerinterp.execution.approvals import is_activatable

    if not is_activatable(matches[0]):
        raise PreflightError(f"approval not activatable: {TASK_ID}/{run_id}")


def _build_image() -> Any:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    image = modal.Image.from_id(PINNED_IMAGE_ID)
    image = attach_current_source_to_existing_image(image)
    return image


def cpu_preflight_remote_job(git_commit_sha: str) -> dict[str, Any]:
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    report = finalize_preflight_report(
        build_cpu_preflight_report(require_exact_cuda_torch_pin=False)
    )
    report["git_commit_sha"] = git_commit_sha
    report["function_qualname"] = cpu_preflight_remote_job.__qualname__
    report["gpu_allocated"] = False
    report["status"] = "ok" if report.get("ok") else "preflight_failed"
    return report


def t008_validation_orchestrator(git_commit_sha: str) -> dict[str, Any]:
    """Remote L40S orchestrator: 32-prompt campaign with durable checkpoints."""
    import modal as modal_mod
    import torch

    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    pre = finalize_preflight_report(
        build_cpu_preflight_report(require_exact_cuda_torch_pin=True)
    )
    if not pre.get("ok"):
        raise RuntimeError(f"GPU-host preflight failed: {pre}")

    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)

    def _flush() -> None:
        volume.commit()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type != "cuda":
        raise RuntimeError("T008 remote requires CUDA")

    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    model, load_meta = load_pretrained_shared_model(
        artifact, device=device, dtype=dtype
    )
    pins = load_huginn_pins()
    meta = dict(load_meta or {})
    loaded_manifest = meta.get("manifest_sha256")
    if not loaded_manifest:
        raise RuntimeError("checkpoint load_meta missing manifest_sha256")
    if loaded_manifest != pins.manifest_sha256:
        raise RuntimeError(
            f"checkpoint manifest_sha256 {loaded_manifest!r} != "
            f"pinned {pins.manifest_sha256!r}"
        )
    if pins.hub_revision != EXPECTED_HUB_REVISION:
        raise RuntimeError(f"unexpected hub_revision {pins.hub_revision!r}")
    if pins.checkpoint_id != EXPECTED_CHECKPOINT_ID:
        raise RuntimeError(f"unexpected checkpoint_id {pins.checkpoint_id!r}")
    if pins.manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError("manifest pin mismatch")
    # Propagate verified pins into load_meta for every causal condition.
    meta["hub_revision"] = pins.hub_revision
    meta["checkpoint_id"] = pins.checkpoint_id
    meta["manifest_sha256"] = pins.manifest_sha256

    catalog = build_prompt_catalog()
    out_root = Path(VOLUME_MOUNT) / STATUS_VOLUME_SUBDIR
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(out_root / "prompt_catalog_sha256.json", {
        "catalog_sha256": catalog["catalog_sha256"],
        "n_prompts": catalog["n_prompts"],
    })
    _flush()
    summary = run_t008_validation_campaign(
        model,
        device=device,
        load_meta=meta,
        out_dir=out_root,
        git_commit_sha=git_commit_sha,
        catalog=catalog,
        on_durable_flush=_flush,
        stop_on_gate_failure=True,
    )
    payload = {
        **summary,
        "host_preflight": {
            k: pre[k]
            for k in (
                "ok",
                "torch",
                "tokenizer",
                "checkpoint_pins",
                "report_sha256",
            )
            if k in pre
        },
        "load_meta": meta,
        "volume_status_root": str(out_root),
        "function_qualname": t008_validation_orchestrator.__qualname__,
        "retries": 0,
        "locked_policy": locked_policy_dict(),
        "policy_id": POLICY_ID,
        "preregistration": statistical_preregistration(),
        "status": "ok" if summary.get("ok") else "failed",
        "orchestrator_timeout_seconds": ORCHESTRATOR_TIMEOUT_SECONDS,
        "genuinely_detached": True,
    }
    write_json(out_root / "remote_payload.json", payload)
    _flush()
    return payload


# Backward-compatible alias.
gpu_t008_remote_job = t008_validation_orchestrator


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


def get_cpu_runtime(*, run_id: str = CPU_PREFLIGHT_RUN_ID) -> dict[str, Any]:
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    require_active_auth(run_id)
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


def get_gpu_runtime(*, run_id: str = GPU_RUN_ID) -> dict[str, Any]:
    global _gpu_runtime
    if _gpu_runtime is not None:
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    require_active_auth(run_id)
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    image = _build_image()
    app = modal.App(name=GPU_APP_NAME)
    orch_kwargs = dict(GPU_KWARGS)
    orch_kwargs["timeout"] = int(ORCHESTRATOR_TIMEOUT_SECONDS)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **orch_kwargs,
    )(t008_validation_orchestrator)
    _gpu_runtime = {
        "app": app,
        "image": image,
        "image_id": PINNED_IMAGE_ID,
        "models_volume": volume,
        "orchestrator": registered,
        "job": registered,
        "kwargs": orch_kwargs,
        "resource_spec": GPU_SPEC.__dict__,
    }
    return _gpu_runtime


def _stop_fn(app: Any, *, app_id: str | None) -> dict[str, Any]:
    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(detail="t008 stop_fn before app_id capture")
    assert app_id is not None
    if app is None:
        return stop_and_verify_by_app_id(str(app_id))
    return stop_and_verify_app(app, app_id=str(app_id))


def execute_cpu_preflight(
    authorization: Authorization | None = None,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    if authorization is None:
        raise PreflightError("CPU preflight refused: authorization missing")
    cpu_run_id = run_id or authorization.run_id or CPU_PREFLIGHT_RUN_ID
    if cpu_run_id != CPU_PREFLIGHT_RUN_ID:
        raise PreflightError(f"unexpected CPU run_id {cpu_run_id!r}")
    require_active_auth(cpu_run_id)
    git_sha = _git_sha()
    evidence = _evidence_dir()
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    try:
        spec, estimated = consume_auth(
            authorization, run_id=cpu_run_id, spec=CPU_SPEC
        )
        reset_t008_runtime()
        runtime = get_cpu_runtime(run_id=cpu_run_id)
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
                "run_id": cpu_run_id,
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
            promote_execution_record("t008_cpu_preflight_result.json", payload)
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
        promote_execution_record("t008_cpu_preflight_failure.json", failure)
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


def launch_detached_t008(
    authorization: Authorization | None = None,
    *,
    require_cpu_preflight_ok: bool = True,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Genuinely detached Modal launch (R4 pattern): detach=True + spawn."""
    if authorization is None:
        raise PreflightError("GPU T008 refused: authorization missing")
    gpu_run_id = run_id or authorization.run_id or GPU_RUN_ID
    if gpu_run_id != GPU_RUN_ID:
        raise PreflightError(f"unexpected GPU run_id {gpu_run_id!r}")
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
    if not campaign.get("ok"):
        raise PreflightError("campaign cost plan not ok; refusing GPU allocation")
    require_active_auth(gpu_run_id)
    assert_checkpoint_acquired()
    git_sha = _git_sha()
    spec, estimated = consume_auth(authorization, run_id=gpu_run_id, spec=GPU_SPEC)
    reset_t008_runtime()
    runtime = get_gpu_runtime(run_id=gpu_run_id)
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
            "run_id": gpu_run_id,
            "app_id": app_id,
            "app_name": GPU_APP_NAME,
            "function_call_id": call_id,
            "git_commit_sha": git_sha,
            "detached": True,
            "genuinely_detached": True,
            "estimated_cost_usd": estimated,
            "ledger_consumed_usd": estimated,
            "ledger_vs_billed_note": (
                "Ledger consumption is the preflight authorization estimate; "
                "Modal billing statements are authoritative for billed spend."
            ),
            "resource_spec": spec.__dict__,
            "image_id": runtime.get("image_id"),
            "policy_id": POLICY_ID,
            "campaign": campaign,
            "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
            "reconnect": reconnect_commands(app_id, call_id),
            "volume_status_dir": f"{MODELS_VOLUME}:/{STATUS_VOLUME_SUBDIR}",
            "volume_checkpoint_subdir": CHECKPOINT_VOLUME_SUBDIR,
            "launched_at_utc": datetime.now(UTC).isoformat(),
            "no_automatic_retries": True,
            "no_sealed_dataset": True,
            "no_H1_H3_tests": True,
            "no_T009": True,
            "intervention_batching_enabled": False,
            "stop_on_mandatory_gate_failure": True,
        }
        write_runtime_record("t008_detached_launch.json", launch)
        promote_execution_record("t008_detached_launch.json", launch)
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
    gate_ok = bool((result or {}).get("ok")) if isinstance(result, dict) else False
    payload = {
        "status": "ok" if gate_ok and term.get("ok") else "failed",
        "operation": "instrumentation_validation_detached",
        "app_id": app_id,
        "function_call_id": function_call_id,
        "result": result,
        "termination_evidence": stop_evidence,
        "termination_verification": term,
        "ok": gate_ok and bool(term.get("ok")),
        "genuinely_detached": True,
        "no_automatic_retries": True,
        "no_sealed_dataset": True,
        "no_H1_H3_tests": True,
        "no_T009": True,
        "intervention_batching_enabled": False,
    }
    write_json(evidence / "finalize_result.json", payload)
    promote_execution_record("t008_finalize_result.json", payload)
    return payload


def execute_gpu_t008(
    authorization: Authorization | None = None,
    *,
    require_cpu_preflight_ok: bool = True,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Launch genuinely detached T008 validation (does not block on completion)."""
    return launch_detached_t008(
        authorization,
        require_cpu_preflight_ok=require_cpu_preflight_ok,
        run_id=run_id,
    )


def construct_pipeline_locally() -> dict[str, Any]:
    reset_t008_runtime()
    plan = construct_execution_plan()
    return {
        **plan,
        "source_attach_modules": list(ATTACHED_SOURCE_MODULES),
        "monitor_protocol": monitored_launch_protocol(),
        "modal_sdk_available": modal is not None,
        "execute_entrypoints_ready": True,
        "launch_entrypoint": "launch_detached_t008",
        "finalize_entrypoint": "finalize_detached_run",
        "genuinely_detached_r4_pattern": True,
        "paid_launch_in_t008_a_r1_forbidden": True,
    }


def write_prepare_report(out_dir: Path | None = None) -> dict[str, Any]:
    from routerinterp.validation.t008_prepare import write_prepare_artifacts

    # Durable prepare artifacts under execution_records/t008_a_r1.
    summary = write_prepare_artifacts(out_dir)
    out = out_dir or (repo_root() / "execution_records" / "t008_a_r1")
    report = construct_pipeline_locally()
    write_json(out / "modal_detached_prepare.json", report)
    return {**summary, "modal_prepare_ok": bool(report.get("ok"))}
