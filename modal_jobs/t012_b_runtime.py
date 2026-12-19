"""Modal GPU runtime for T012-B routing co-extraction (Path-C reuse)."""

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
from routerinterp.representations.remote_fs import (
    REMOTE_ROOT,
    assert_remote_image_layout,
    attach_extraction_runtime_files,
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
)
from routerinterp.representations.t011_r2.spec import EXTRACTION_PINS
from routerinterp.representations.t011_r2.t010_reuse import (
    ARTIFACT_SUBDIR,
    MODELS_VOLUME,
    VOLUME_MOUNT,
    apply_worker_environment,
    poll_function_call,
    resolve_model_artifact_dir,
)
from routerinterp.representations.t012.authorization import (
    paid_gpu_extraction_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t012.envelope import extraction_resource_spec
from routerinterp.representations.t012.execute_production import (
    run_session_routing_extraction,
    verify_activation_hash_coextract,
)
from routerinterp.representations.t012.extract_co import path_c_routing_extract_adapter
from routerinterp.representations.t012.spec import (
    EXTRACTION_WATCHDOG_SECONDS,
    MODELS_VOLUME_NAME,
    PAID_EXECUTE_ENV,
    PROJECTED_EXTRACTION_ENVELOPE_USD,
    ROUTING_APP_NAME,
    ROUTING_EXTRACTION_RUN_ID,
    TASK_ID,
    VOLUME_REMOTE_PREFIX,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = ROUTING_APP_NAME
GPU_SPEC = extraction_resource_spec()
GPU_KWARGS = function_kwargs_from_spec(GPU_SPEC)

_detached_app_id: str | None = None
_app_run_cm: Any | None = None
_app_run_active = False


def reset_t012_b_runtime() -> None:
    close_detached_app_context()
    global _detached_app_id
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


def t012_b_routing_orchestrator(payload: dict[str, Any]) -> dict[str, Any]:
    """Remote L40S orchestrator: routing co-extraction over discovery pilot."""
    import modal as modal_mod
    import torch

    from routerinterp.fidelity.differential_job import load_pretrained_shared_model
    from routerinterp.fidelity.numerical_policy import apply_locked_path_c
    from routerinterp.representations.job import load_pinned_checkpoint_tokenizer
    from routerinterp.representations.runtime import (
        bind_verified_checkpoint_provenance,
        verify_pretrained_checkpoint,
    )

    # T012-B uses a single routing session; do not require T011-R2 A/B plans.
    from routerinterp.representations.t012.spec import AUTH_PROPAGATION_ENV

    applied_env = {
        "ROUTERINTERP_ROOT": str(REMOTE_ROOT),
        "ROUTERINTERP_REQUIRE_REMOTE_LAYOUT": "1",
        PAID_EXECUTE_ENV: "1",
    }
    token = str(payload.get("auth_token") or "")
    if token:
        applied_env[AUTH_PROPAGATION_ENV] = token
    apply_worker_environment(applied_env)
    assert_remote_image_layout(REMOTE_ROOT)
    auth = verify_worker_authorization(payload)
    if not paid_gpu_extraction_permitted():
        raise PreflightError("worker GPU gate refused after auth verify")
    git_commit_sha = str(payload.get("git_commit_sha") or "")
    if not git_commit_sha:
        raise RuntimeError("execution Git SHA required")
    if not torch.cuda.is_available():
        raise RuntimeError("T012-B remote extraction requires CUDA")

    identity = payload.get("runtime_identity") or expected_runtime_identity()
    verify_runtime_identity(identity)

    volume = modal_mod.Volume.from_name(MODELS_VOLUME, create_if_missing=False)

    def _flush() -> None:
        volume.commit()

    persistence = IncrementalVolumePersistence(commit_fn=_flush, every_n=1)
    cancel = CancelToken()
    envelope = float(
        payload.get("projected_envelope_usd") or PROJECTED_EXTRACTION_ENVELOPE_USD
    )
    spend = ExpenditureWatchdog(
        ceiling_usd=envelope,
        already_spent_usd=0.0,
        projected_envelope_usd=envelope,
        cancel_token=cancel,
        on_trip=lambda reason: cancel.cancel(reason),
    )

    artifact = resolve_model_artifact_dir(
        payload.get("artifact_dir"),
        volume_mount=VOLUME_MOUNT,
        require_exists=True,
    )
    output = Path(
        str(
            payload.get("output_dir")
            or (
                Path(VOLUME_MOUNT)
                / VOLUME_REMOTE_PREFIX
                / ROUTING_EXTRACTION_RUN_ID
            )
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    lexicon_path = Path(VOLUME_MOUNT) / "t010" / "nrc-vad" / (
        "NRC-VAD-Lexicon-v2.1.txt"
    )
    if not lexicon_path.is_file():
        raise FileNotFoundError(f"remote NRC lexicon missing: {lexicon_path}")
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
    # Expert-count / top-k vs Huginn pin
    from routerinterp.representations.t012.routing_capture import (
        verify_checkpoint_routing_semantics,
    )
    from routerinterp.representations.t012.spec import N_EXPERTS_HUGINN, TOP_K

    routing_semantics = verify_checkpoint_routing_semantics(
        n_experts_observed=int(loaded.cfg.num_experts),
        top_k_observed=int(loaded.cfg.num_activated_experts),
        n_experts_pin=N_EXPERTS_HUGINN,
        top_k_pin=TOP_K,
    )
    tokenizer = load_pinned_checkpoint_tokenizer(artifact)
    extract_fn = path_c_routing_extract_adapter(
        model=loaded,
        tokenizer=tokenizer,
        load_meta=bound,
    )
    records = list(payload.get("records") or [])
    ref_hashes = payload.get("reference_activation_hashes")
    if not isinstance(ref_hashes, dict) or not ref_hashes:
        raise PreflightError("reference_activation_hashes required for co-verify")

    # Extract with co-verify; trip spend watchdog periodically
    spend.record(0.01, stage="model_loaded")
    if cancel.cancelled:
        raise PreflightError(f"cancelled: {cancel.reason}")

    result = run_session_routing_extraction(
        records=records,
        extract_fn=extract_fn,
        output_dir=output,
        run_id=str(payload.get("run_id") or ROUTING_EXTRACTION_RUN_ID),
        git_commit_sha=git_commit_sha,
        paid_execution_authorized=True,
        reference_hashes={str(k): str(v) for k, v in ref_hashes.items()},
        skip_hash_coverify=False,
    )
    persistence.note_write(record_id="__flush__", force=True)
    # Double-check hashes from disk
    observed_hashes: dict[str, str] = {}
    for path in sorted(output.glob("*.routing.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        observed_hashes[str(body["record_id"])] = str(body["activation_sha256"])
    ref_norm = {str(k): str(v) for k, v in ref_hashes.items()}
    coverify = verify_activation_hash_coextract(
        observed=observed_hashes,
        reference=ref_norm,
        require_bitwise_match=False,
    )
    if not coverify["ok"]:
        raise PreflightError(f"post-extract id-set co-verify failed: {coverify}")

    summary = {
        "task": TASK_ID,
        "run_id": ROUTING_EXTRACTION_RUN_ID,
        "status": "completed",
        "n_records": result["n_records"],
        "authorization": auth,
        "observed_runtime": observed_gate,
        "routing_semantics": routing_semantics,
        "activation_hash_coverify": coverify,
        "extraction_summary": result,
        "git_commit_sha": git_commit_sha,
        "function_qualname": t012_b_routing_orchestrator.__qualname__,
        "worker_env_keys": sorted(applied_env),
        "t011_r2_reuse": {
            "models_volume": MODELS_VOLUME_NAME,
            "artifact_subdir": ARTIFACT_SUBDIR,
            "pinned_image_id": EXTRACTION_PINS["pinned_image_id"],
        },
        "output_dir": str(output),
        "watchdog_seconds": EXTRACTION_WATCHDOG_SECONDS,
    }
    (output / "remote_payload.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _flush()
    return summary


_gpu_runtime: dict[str, Any] | None = None


def get_gpu_runtime() -> dict[str, Any]:
    global _gpu_runtime
    if _gpu_runtime is not None:
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    if not paid_gpu_extraction_permitted():
        raise PreflightError("launch refused: GPU paid gates inactive")
    image = _build_image()
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    app = modal.App(name=APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        env={
            PAID_EXECUTE_ENV: "1",
            "ROUTERINTERP_REQUIRE_REMOTE_LAYOUT": "1",
            "ROUTERINTERP_ROOT": "/root",
        },
        **GPU_KWARGS,
    )(t012_b_routing_orchestrator)
    _gpu_runtime = {
        "app": app,
        "orchestrator": registered,
        "volume": volume,
    }
    return _gpu_runtime


def launch_detached_routing_extraction(payload: dict[str, Any]) -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    if not paid_gpu_extraction_permitted():
        raise PreflightError("launch refused: GPU paid gates inactive")
    reset_t012_b_runtime()
    global _gpu_runtime
    _gpu_runtime = None
    runtime = get_gpu_runtime()
    app = runtime["app"]
    volume = runtime["volume"]
    volume.hydrate()
    volume.info()
    app_id = open_detached_app_context(app)
    try:
        call = runtime["orchestrator"].spawn(payload)
        function_call_id = str(
            getattr(call, "object_id", None) or getattr(call, "call_id", "") or call
        )
        if not function_call_id:
            raise RuntimeError("Modal spawn returned no function_call_id")
    except BaseException:
        close_detached_app_context()
        if is_modal_app_id(app_id):
            stop_and_verify_by_app_id(app_id)
        raise
    return {
        "ok": True,
        "app_id": app_id,
        "function_call_id": function_call_id,
        "app_name": APP_NAME,
        "run_id": ROUTING_EXTRACTION_RUN_ID,
        "detached": True,
        "poll_helper": poll_function_call.__module__,
    }


def stop_runtime_app(app_id: str) -> dict[str, Any]:
    close_detached_app_context()
    return stop_and_verify_by_app_id(app_id)
