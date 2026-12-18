"""Modal GPU runtime for T011-R2 paired Path-C re-extraction.

Registers a real L40S session orchestrator (one session per function
invocation / container). Paid launch remains fail-closed until authorized.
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
from routerinterp.fidelity.calibration_runtime import (
    attach_current_source_to_existing_image,
)
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.representations.remote_fs import (
    REMOTE_ROOT,
    assert_remote_image_layout,
    attach_extraction_runtime_files,
)
from routerinterp.representations.t011_r2.execute_modal import (
    paid_execution_permitted,
    path_c_extract_one_adapter,
    preflight_modal_extraction,
    run_session_extraction,
)
from routerinterp.representations.t011_r2.pins import (
    expected_runtime_identity,
    verify_runtime_identity,
)
from routerinterp.representations.t011_r2.safeguards import production_resource_spec
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    EXTRACTION_PINS,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    RUN_ID_SESSION_A,
    RUN_ID_SESSION_B,
    TASK_ID,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = "routerinterp-pytorch-l40s-t011-r2-extraction"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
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

    os.environ["ROUTERINTERP_ROOT"] = str(REMOTE_ROOT)
    assert_remote_image_layout(REMOTE_ROOT)
    if not paid_execution_permitted():
        raise PreflightError("T011-R2 remote orchestrator refused: not authorized")
    git_commit_sha = str(payload.get("git_commit_sha") or "")
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    session_id = str(payload.get("session_id") or "")
    if session_id not in {PROPOSED_SESSION_A, PROPOSED_SESSION_B}:
        raise PreflightError(f"unknown session_id {session_id!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("T011-R2 remote extraction requires CUDA")

    identity = payload.get("runtime_identity") or expected_runtime_identity()
    verify_runtime_identity(identity)

    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)

    def _flush() -> None:
        volume.commit()

    artifact = Path(str(payload.get("artifact_dir") or ""))
    if not artifact.is_dir():
        artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    output = Path(
        str(
            payload.get("output_dir")
            or (Path(VOLUME_MOUNT) / "t011_r2" / session_id)
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    lexicon_path = Path(VOLUME_MOUNT) / "t010" / "nrc-vad" / (
        "NRC-VAD-Lexicon-v2.1.txt"
    )
    if lexicon_path.is_file():
        os.environ["ROUTERINTERP_VAD_LEXICON"] = str(lexicon_path)

    device = torch.device("cuda")
    loaded, meta = load_pretrained_shared_model(
        artifact, device=device, dtype=torch.bfloat16
    )
    path_switch = apply_locked_path_c(loaded)
    bound = bind_verified_checkpoint_provenance(dict(meta))
    loaded.load_meta = dict(bound)  # type: ignore[attr-defined]
    checkpoint_verified = verify_pretrained_checkpoint(loaded, bound)
    tokenizer = load_pinned_checkpoint_tokenizer(artifact)
    extract_fn = path_c_extract_one_adapter(
        model=loaded,
        tokenizer=tokenizer,
        load_meta=bound,
    )
    records = list(payload.get("records") or [])
    result = run_session_extraction(
        session_id=session_id,
        records=records,
        runtime_identity=identity,
        extract_fn=extract_fn,
        lifecycle_meta={
            "process_isolation": "separate_os_process_required",
            "model_initialization": "cold_load_from_pinned_checkpoint",
            "model_init_id": f"init-{session_id}-{os.getpid()}",
            "pid": os.getpid(),
            "path_switch": path_switch,
            "checkpoint_verified": checkpoint_verified.get("ok"),
        },
        output_dir=output,
        paid_execution_authorized=True,
        resume=True,
    )
    # Persist compact summary (activations already on volume as .npy).
    summary = {
        "session_id": session_id,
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
    }
    (output / "remote_payload.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _flush()
    # Do not return full activation tensors through Modal.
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
    kwargs = function_kwargs_from_spec(production_resource_spec())
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    image = _build_image()
    app = modal.App(name=APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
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
        "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
    }
    return _gpu_runtime


def launch_paired_sessions(
    *,
    records: list[dict[str, Any]],
    git_commit_sha: str,
    preflight: dict[str, Any],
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
    app_id = open_detached_app_context(app)
    try:
        orchestrator = runtime["orchestrator"]
        identity = expected_runtime_identity()
        calls = {}
        for session_id, run_id in (
            (PROPOSED_SESSION_A, RUN_ID_SESSION_A),
            (PROPOSED_SESSION_B, RUN_ID_SESSION_B),
        ):
            payload = {
                "session_id": session_id,
                "run_id": run_id,
                "records": records,
                "git_commit_sha": git_commit_sha,
                "runtime_identity": identity,
                "output_dir": f"{VOLUME_MOUNT}/t011_r2/{session_id}",
                "paid_execution_authorized": True,
            }
            call = orchestrator.spawn(payload)
            calls[session_id] = {
                "object_id": str(getattr(call, "object_id", "") or call),
                "run_id": run_id,
            }
    except BaseException:
        close_detached_app_context()
        if app_id and is_modal_app_id(app_id):
            stop_and_verify_by_app_id(app_id)
        raise
    return {
        "ok": True,
        "app_id": app_id,
        "app_name": APP_NAME,
        "git_commit_sha": git_commit_sha,
        "detached": True,
        "sessions_spawned": calls,
        "preflight": preflight,
        "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
        "note": (
            "Sessions A and B are separate Modal function invocations and "
            "therefore independent OS processes with cold model loads."
        ),
    }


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
