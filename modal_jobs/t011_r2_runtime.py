"""Modal GPU runtime for T011-R2 paired Path-C re-extraction.

Reuses the successfully executed T010 Modal infrastructure for function-call
polling, volume naming, and artifact-path resolution. Registers a real L40S
session orchestrator (one session per function invocation / container). Paid
launch remains fail-closed until authorized.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.modal_cancel import (
    is_modal_app_id,
    stop_and_verify_by_app_id,
)
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.fidelity.calibration_runtime import (
    attach_current_source_to_existing_image,
)
from routerinterp.representations.remote_fs import (
    REMOTE_ROOT,
    assert_remote_image_layout,
    attach_extraction_runtime_files,
)
from routerinterp.representations.t011_r2.authorization import (
    paid_execution_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.execute_modal import (
    path_c_extract_one_adapter,
    preflight_modal_extraction,
    run_session_extraction,
)
from routerinterp.representations.t011_r2.pins import (
    expected_runtime_identity,
    verify_observed_runtime_properties,
    verify_runtime_identity,
)
from routerinterp.representations.t011_r2.safeguards import (
    CancelToken,
    ExpenditureWatchdog,
    IncrementalVolumePersistence,
    production_resource_spec,
    verify_checkpoint_integrity,
)
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    AUTH_PROPAGATION_ENV,
    EXTRACTION_PINS,
    PAID_EXECUTE_ENV,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    RUN_ID_SESSION_A,
    RUN_ID_SESSION_B,
    TASK_ID,
)
from routerinterp.representations.t011_r2.t010_reuse import (
    ARTIFACT_SUBDIR,
    MODELS_VOLUME,
    VOLUME_MOUNT,
    apply_worker_environment,
    poll_function_call,
    resolve_model_artifact_dir,
    session_volume_remote,
    worker_environment,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = "routerinterp-pytorch-l40s-t011-r2-extraction"
GPU_SPEC = production_resource_spec()
GPU_KWARGS = function_kwargs_from_spec(GPU_SPEC)

_gpu_runtime: dict[str, Any] | None = None
_detached_app_id: str | None = None
_app_run_cm: Any | None = None
_app_run_active = False


def reset_t011_r2_runtime() -> None:
    close_detached_app_context()
    global _gpu_runtime, _detached_app_id
    _gpu_runtime = None
    _detached_app_id = None


def app_run_context_is_active() -> bool:
    return bool(_app_run_active)


def open_detached_app_context(app: Any) -> str:
    global _app_run_cm, _app_run_active, _detached_app_id
    if app_run_context_is_active():
        raise PreflightError("detached app.run context is already active")
    cm = app.run(detach=True)
    cm.__enter__()
    _app_run_cm = cm
    _app_run_active = True
    app_id = str(getattr(app, "app_id", "") or "")
    if not is_modal_app_id(app_id):
        close_detached_app_context()
        raise RuntimeError(f"missing Modal app_id after detach: {app_id!r}")
    _detached_app_id = app_id
    return app_id


def close_detached_app_context() -> None:
    global _app_run_cm, _app_run_active
    cm = _app_run_cm
    _app_run_cm = None
    _app_run_active = False
    if cm is not None:
        cm.__exit__(None, None, None)


def _build_image() -> Any:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    image = modal.Image.from_id(EXTRACTION_PINS["pinned_image_id"])
    image = attach_current_source_to_existing_image(image)
    image = image.add_local_python_source("modal_jobs", copy=True)
    image = attach_extraction_runtime_files(image, root=repo_root())
    return image


def _observed_runtime_from_load(
    *,
    bound: dict[str, Any],
    checkpoint_verified: dict[str, Any],
    path_switch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build observed remote properties from worker load_meta (not launcher)."""
    import torch

    dtype_name = "bfloat16"
    try:
        dtype_name = str(torch.bfloat16).replace("torch.", "")
    except Exception:  # noqa: BLE001
        pass
    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    return {
        "checkpoint_hash": bound.get("manifest_sha256") or bound.get("checkpoint_hash"),
        "manifest_sha256": bound.get("manifest_sha256"),
        "checkpoint_id": bound.get("checkpoint_id"),
        "hub_revision": bound.get("hub_revision"),
        "tokenizer_json_sha256": checkpoint_verified.get("tokenizer_json_sha256"),
        "tokenizer_revision": EXTRACTION_PINS["tokenizer_revision"],
        "dtype": dtype_name,
        "policy_id": EXTRACTION_PINS["policy_id"],
        "path_id": EXTRACTION_PINS["path_id"],
        "n_recurrences": EXTRACTION_PINS["n_recurrences"],
        "physical_layer": EXTRACTION_PINS["physical_layer"],
        "batch_size": EXTRACTION_PINS["batch_size"],
        "special_token_policy": EXTRACTION_PINS["special_token_policy"],
        "torch_cuda_pin": getattr(torch.version, "cuda", None),
        "torch_version": str(torch.__version__),
        "gpu": "L40S",
        "gpu_name": gpu_name,
        "pinned_image_id": os.environ.get("MODAL_IMAGE_ID")
        or EXTRACTION_PINS["pinned_image_id"],
        "path_switch": path_switch,
    }


def t011_r2_session_orchestrator(payload: dict[str, Any]) -> dict[str, Any]:
    """Remote L40S orchestrator: one controlled session per container."""
    import modal as modal_mod
    import torch

    from routerinterp.fidelity.differential_job import load_pretrained_shared_model
    from routerinterp.fidelity.numerical_policy import apply_locked_path_c
    from routerinterp.representations.job import load_pinned_checkpoint_tokenizer
    from routerinterp.representations.runtime import (
        bind_verified_checkpoint_provenance,
        verify_pretrained_checkpoint,
    )

    session_id = str(payload.get("session_id") or "")
    if session_id not in {PROPOSED_SESSION_A, PROPOSED_SESSION_B}:
        raise PreflightError(f"unknown session_id {session_id!r}")

    # Propagate session + auth environment before any other worker work.
    applied_env = apply_worker_environment(
        worker_environment(
            session_id=session_id,
            auth_token=str(payload.get("auth_token") or "") or None,
            remote_root=str(REMOTE_ROOT),
        )
    )
    assert_remote_image_layout(REMOTE_ROOT)
    auth = verify_worker_authorization(payload)
    git_commit_sha = str(payload.get("git_commit_sha") or "")
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    if not torch.cuda.is_available():
        raise RuntimeError("T011-R2 remote extraction requires CUDA")

    identity = payload.get("runtime_identity") or expected_runtime_identity()
    verify_runtime_identity(identity)

    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)

    def _flush() -> None:
        volume.commit()

    persistence = IncrementalVolumePersistence(commit_fn=_flush, every_n=1)
    cancel = CancelToken()

    artifact = resolve_model_artifact_dir(
        payload.get("artifact_dir"),
        volume_mount=VOLUME_MOUNT,
        require_exists=True,
    )
    output = Path(
        str(
            payload.get("output_dir")
            or (Path(VOLUME_MOUNT) / session_volume_remote(session_id))
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    lexicon_path = Path(VOLUME_MOUNT) / "t010" / "nrc-vad" / (
        "NRC-VAD-Lexicon-v2.1.txt"
    )
    if not lexicon_path.is_file():
        raise FileNotFoundError(
            f"remote NRC lexicon missing: {lexicon_path} (IER-01-F9 fail-closed)"
        )
    os.environ["ROUTERINTERP_VAD_LEXICON"] = str(lexicon_path)

    device = torch.device("cuda")
    loaded, meta = load_pretrained_shared_model(
        artifact, device=device, dtype=torch.bfloat16
    )
    path_switch = apply_locked_path_c(loaded)
    bound = bind_verified_checkpoint_provenance(dict(meta))
    loaded.load_meta = dict(bound)  # type: ignore[attr-defined]
    checkpoint_verified = verify_pretrained_checkpoint(loaded, bound)
    observed = _observed_runtime_from_load(
        bound=bound,
        checkpoint_verified=checkpoint_verified,
        path_switch=path_switch if isinstance(path_switch, dict) else {"ok": True},
    )
    observed_gate = verify_observed_runtime_properties(observed)
    tokenizer = load_pinned_checkpoint_tokenizer(artifact)
    extract_fn = path_c_extract_one_adapter(
        model=loaded,
        tokenizer=tokenizer,
        load_meta=bound,
    )
    records = list(payload.get("records") or [])
    run_id = str(
        payload.get("run_id")
        or (
            RUN_ID_SESSION_A
            if session_id == PROPOSED_SESSION_A
            else RUN_ID_SESSION_B
        )
    )
    cuda_uuid = None
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            cuda_uuid = str(getattr(props, "uuid", None) or "")
        except Exception:  # noqa: BLE001
            cuda_uuid = None
    launch_id = str(payload.get("launch_id") or payload.get("app_id") or "")
    result = run_session_extraction(
        session_id=session_id,
        records=records,
        runtime_identity=identity,
        extract_fn=extract_fn,
        lifecycle_meta={
            "process_isolation": "separate_os_process_required",
            "model_initialization": "cold_load_from_pinned_checkpoint",
            "model_init_id": f"init-{session_id}-{os.getpid()}-{launch_id}",
            "pid": os.getpid(),
            "container_id": os.environ.get("MODAL_TASK_ID")
            or os.environ.get("HOSTNAME"),
            "cuda_device_uuid": cuda_uuid,
            "path_switch": path_switch,
            "checkpoint_verified": checkpoint_verified.get("ok"),
            "artifact_dir": str(artifact),
            "worker_env_keys": sorted(applied_env),
        },
        output_dir=output,
        paid_execution_authorized=True,
        resume=False,
        execution_sha=git_commit_sha,
        run_id=run_id,
        volume_persistence=persistence,
        observed_runtime=observed,
        cancel_token=cancel,
        launch_id=launch_id or None,
        function_call_id=str(payload.get("function_call_id") or "") or None,
    )
    integrity = verify_checkpoint_integrity(
        output,
        expected_run_id=run_id,
        expected_execution_sha=git_commit_sha,
        require_complete=(result["status"] == "completed"),
    )
    summary = {
        "session_id": session_id,
        "run_id": run_id,
        "n_records": result["n_records"],
        "n_iterations": result["n_iterations"],
        "model_dim": result["model_dim"],
        "status": result["status"],
        "lifecycle": result["lifecycle"],
        "git_commit_sha": git_commit_sha,
        "task": TASK_ID,
        "function_qualname": t011_r2_session_orchestrator.__qualname__,
        "policy_id": EXTRACTION_PINS["policy_id"],
        "completed_ids": sorted(result["activations"]),
        "authorization": auth,
        "observed_runtime": observed_gate,
        "volume_persistence": result.get("volume_persistence"),
        "activation_hashes": result.get("activation_hashes"),
        "checkpoint_integrity": integrity,
        "artifact_dir": str(artifact),
        "worker_env_propagated": True,
        "t010_reuse": {
            "models_volume": MODELS_VOLUME,
            "artifact_subdir": ARTIFACT_SUBDIR,
            "poll_helper": "modal_jobs.t010_runtime.poll_function_call",
        },
    }
    (output / "remote_payload.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _flush()
    summary["activations_persisted"] = True
    summary["output_dir"] = str(output)
    return summary


def get_gpu_runtime() -> dict[str, Any]:
    global _gpu_runtime
    if _gpu_runtime is not None:
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    if not paid_execution_permitted():
        raise PreflightError(
            f"{TASK_ID} Modal GPU runtime refused until paid execution is authorized"
        )
    from routerinterp.representations.t011_r2.safeguards import (
        require_single_use_function_kwargs,
    )

    kwargs = function_kwargs_from_spec(production_resource_spec())
    require_single_use_function_kwargs(kwargs)
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    image = _build_image()
    app = modal.App(name=APP_NAME)
    # Propagate paid-execute + auth env onto the remote worker containers.
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        env={
            PAID_EXECUTE_ENV: "1",
            AUTH_PROPAGATION_ENV: "",  # overwritten per-spawn via payload + worker
            "ROUTERINTERP_REQUIRE_REMOTE_LAYOUT": "1",
            "ROUTERINTERP_ROOT": str(REMOTE_ROOT),
        },
        **kwargs,
    )(t011_r2_session_orchestrator)
    _gpu_runtime = {
        "app": app,
        "image": image,
        "image_id": EXTRACTION_PINS["pinned_image_id"],
        "models_volume": volume,
        "orchestrator": registered,
        "kwargs": dict(kwargs),
        "resource_spec": production_resource_spec().__dict__,
        "single_use_gate": require_single_use_function_kwargs(kwargs),
        "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
        "worker_env_keys": [
            PAID_EXECUTE_ENV,
            AUTH_PROPAGATION_ENV,
            "ROUTERINTERP_REQUIRE_REMOTE_LAYOUT",
            "ROUTERINTERP_ROOT",
        ],
        "t010_reuse": True,
    }
    return _gpu_runtime


def launch_paired_sessions(
    *,
    records: list[dict[str, Any]],
    git_commit_sha: str,
    preflight: dict[str, Any],
    auth_by_session: dict[str, dict[str, Any]] | None = None,
    already_spent_usd: float = 0.0,
) -> dict[str, Any]:
    """Create detached app and spawn independent session-A and session-B jobs."""
    if not paid_execution_permitted():
        raise PreflightError("paired session launch refused: not authorized")
    reset_t011_r2_runtime()
    runtime = get_gpu_runtime()
    app = runtime["app"]
    volume = runtime["models_volume"]
    volume.hydrate()
    volume.info()
    cancel = CancelToken()
    envelope = float(
        preflight.get("expenditure_estimate", {}).get("paired_sessions_envelope_usd")
        or preflight.get("cumulative", {}).get("projected_usd")
        or 0.0
    )

    def _stop() -> dict[str, Any]:
        app_id = _detached_app_id or ""
        if app_id and is_modal_app_id(app_id):
            return stop_and_verify_by_app_id(app_id)
        return {"stopped": False, "reason": "no_app_id"}

    expenditure = ExpenditureWatchdog(
        ceiling_usd=PILOT_PLANNING_CEILING_USD,
        already_spent_usd=already_spent_usd,
        projected_envelope_usd=envelope,
        cancel_token=cancel,
        on_trip=lambda _reason: _stop(),
    )
    agg = AggregateWatchdog(
        limit_seconds=AGGREGATE_WATCHDOG_SECONDS,
        stop_fn=_stop,
    )
    # IER-01-F6: start background poller before blocking app.run / spawn.
    agg.start()
    poller = agg.start_background_poller(interval_seconds=1.0)
    agg.mark_stage("pre_detach")
    app_id: str | None = None
    try:
        app_id = open_detached_app_context(app)
        expenditure.record(0.0, stage="app_detached")
        agg.raise_if_failed()
        orchestrator = runtime["orchestrator"]
        identity = expected_runtime_identity()
        artifact_dir = str(Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR)
        launch_id = app_id
        calls = {}
        for session_id, run_id in (
            (PROPOSED_SESSION_A, RUN_ID_SESSION_A),
            (PROPOSED_SESSION_B, RUN_ID_SESSION_B),
        ):
            if cancel.cancelled:
                raise PreflightError(cancel.reason or "cancel_requested")
            agg.raise_if_failed()
            auth = (auth_by_session or {}).get(session_id) or {
                "paid_execution_authorized": True,
                "git_commit_sha": git_commit_sha,
                "run_id": run_id,
            }
            remote = session_volume_remote(session_id, launch_id=launch_id)
            payload = {
                **auth,
                "session_id": session_id,
                "run_id": run_id,
                "records": records,
                "git_commit_sha": git_commit_sha,
                "runtime_identity": identity,
                "artifact_dir": artifact_dir,
                "output_dir": f"{VOLUME_MOUNT}/{remote}",
                "paid_execution_authorized": True,
                "launch_id": launch_id,
                "app_id": app_id,
            }
            call = orchestrator.spawn(payload)
            object_id = str(getattr(call, "object_id", "") or call)
            calls[session_id] = {
                "object_id": object_id,
                "function_call_id": object_id,
                "run_id": run_id,
                "auth_token_present": bool(payload.get("auth_token")),
                "artifact_dir": artifact_dir,
                "output_dir": payload["output_dir"],
                "volume_remote": remote,
                "launch_id": launch_id,
            }
        agg.mark_stage("sessions_spawned")
        expenditure.record(envelope, stage="spawn_complete")
    except BaseException:
        close_detached_app_context()
        if app_id and is_modal_app_id(app_id):
            stop_and_verify_by_app_id(app_id)
        raise
    finally:
        agg.stop_background_poller(poller)
    return {
        "ok": True,
        "app_id": app_id,
        "launch_id": app_id,
        "app_name": APP_NAME,
        "git_commit_sha": git_commit_sha,
        "detached": True,
        "sessions_spawned": calls,
        "preflight": preflight,
        "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
        "aggregate_watchdog_stages": agg.stages,
        "expenditure_events": expenditure.events,
        "worker_env_keys": runtime.get("worker_env_keys"),
        "single_use_containers": True,
        "max_inputs": 1,
        "t010_reuse": True,
        "note": (
            "Sessions A and B are separate Modal function invocations with "
            "single_use_containers=True (max_inputs=1), guaranteeing independent "
            "OS processes and cold model loads. Artifact paths are launch-unique "
            "(app_id scoped). Call monitor_paired_sessions to keep watchdogs "
            "active through verified termination."
        ),
    }


def monitor_paired_sessions(
    *,
    app_id: str,
    sessions_spawned: dict[str, dict[str, Any]],
    already_spent_usd: float = 0.0,
    projected_envelope_usd: float = 0.0,
) -> dict[str, Any]:
    """Keep watchdogs active while polling T010-style FunctionCall.get."""
    from routerinterp.representations.t011_r2.lifecycle import (
        ProductionModalBackend,
        monitor_until_termination,
    )

    return monitor_until_termination(
        app_id=app_id,
        sessions_spawned=sessions_spawned,
        backend=ProductionModalBackend(),
        already_spent_usd=already_spent_usd,
        projected_envelope_usd=projected_envelope_usd,
    )


def remote_preflight(payload: dict[str, Any]) -> dict[str, Any]:
    return preflight_modal_extraction(
        projected_usd=payload.get("projected_usd"),
        runtime_identity=payload.get("runtime_identity"),
        git_commit_sha=payload.get("git_commit_sha"),
        working_tree=payload.get("working_tree"),
        already_spent_usd=payload.get("already_spent_usd", 0.0),
    )


def cancel_app(app_id: str) -> dict[str, Any]:
    return stop_and_verify_by_app_id(app_id)


# Explicit re-export of the T010 poller for callers that import this module.
__all__ = [
    "APP_NAME",
    "cancel_app",
    "close_detached_app_context",
    "get_gpu_runtime",
    "launch_paired_sessions",
    "monitor_paired_sessions",
    "open_detached_app_context",
    "poll_function_call",
    "remote_preflight",
    "reset_t011_r2_runtime",
    "t011_r2_session_orchestrator",
]
