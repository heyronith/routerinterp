"""Executable Modal pipeline for minimal PyTorch Huginn runtime (T005-S0).

Standard PyTorch + safetensors + tokenizers only. No custom CUDA / FA3 /
xllm_extension compilation.

Importing this module does **not** download weights, create volumes, or launch
jobs. Remote entrypoints go through guarded execute_* helpers after
authorization is activated (status=active).
"""

from __future__ import annotations

import inspect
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
from routerinterp.execution.s0_deps import (
    PINNED_NUMPY,
    PINNED_SAFETENSORS,
    PINNED_TOKENIZERS,
    PINNED_TORCH,
    PINNED_TORCH_BASE,
    TORCH_CUDA_INDEX,
)
from routerinterp.execution.s0_lifecycle import (
    OPERATION_RUN_IDS as S0_OPERATION_RUN_IDS,
)
from routerinterp.execution.s0_lifecycle import (
    REQUIRED_WORKSPACE_ID,
    TASK_ID,
    aggregate_watchdog_seconds,
    assert_checkpoint_acquired,
    consume_authorization,
    credential_profile_overrides,
)
from routerinterp.execution.s0_records import (
    promote_execution_record,
    write_checkpoint_success_record,
    write_runtime_record,
)
from routerinterp.execution.watchdog import AggregateWatchdog
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.retrieval import PINNED_HUGGINGFACE_HUB
from routerinterp.models.s0_estimate import (
    CAMPAIGN_CAP_USD,
    checkpoint_download_spec,
    image_create_spec,
    l40s_smoke_spec,
    t005s0_cost_plan,
    volume_create_spec,
)
from routerinterp.models.versions import require_approved_version

try:
    import modal
except ImportError:  # pragma: no cover - local without modal
    modal = None  # type: ignore[assignment]

PINNED_MODAL_SDK = "1.7.0"

DOWNLOAD_APP_NAME = "routerinterp-pytorch-download"
SMOKE_APP_NAME = "routerinterp-pytorch-l40s-smoke"
IMAGE_APP_NAME = "routerinterp-pytorch-image"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
REMOTE_ROOT = "/opt/routerinterp"
DEFAULT_RONITHWORKS_HF_SECRET = "hf-token"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

SMOKE_TIMEOUT_SECONDS = 900
SMOKE_STARTUP_TIMEOUT_SECONDS = 300
SMOKE_RETRIES = 0
SMOKE_MAX_CONTAINERS = 1
SMOKE_MIN_CONTAINERS = 0
SMOKE_SCALEDOWN_WINDOW = 10
SMOKE_GPU = "L40S"

APPROVED_CONFIG_FILES = (
    "configs/model.toml",
    "configs/compute.toml",
)

DOWNLOAD_SPEC = checkpoint_download_spec()
VOLUME_CREATE_SPEC = volume_create_spec()
SMOKE_SPEC = l40s_smoke_spec()
IMAGE_CREATE_SPEC = image_create_spec()

DOWNLOAD_KWARGS = function_kwargs_from_spec(DOWNLOAD_SPEC)
SMOKE_KWARGS = function_kwargs_from_spec(SMOKE_SPEC)
IMAGE_KWARGS = function_kwargs_from_spec(IMAGE_CREATE_SPEC)

OPERATION_RUN_IDS = dict(S0_OPERATION_RUN_IDS)
OPERATION_RUN_IDS["total"] = "T005-S0-total"

_cpu_runtime: dict[str, Any] | None = None
_smoke_runtime: dict[str, Any] | None = None
_image_runtime: dict[str, Any] | None = None


def hf_secret_name() -> str:
    return os.environ.get(
        "ROUTERINTERP_HF_SECRET_NAME", DEFAULT_RONITHWORKS_HF_SECRET
    )


def pytorch_image_packages() -> list[str]:
    """Pinned package identities for the executable image (no custom CUDA)."""
    return [
        f"huggingface_hub=={PINNED_HUGGINGFACE_HUB}",
        "hf_xet",
        f"safetensors=={PINNED_SAFETENSORS}",
        f"tokenizers=={PINNED_TOKENIZERS}",
        f"numpy=={PINNED_NUMPY}",
        # Torch installed separately from the CUDA index in _build_image.
    ]


def pinned_dependency_manifest() -> dict[str, str]:
    return {
        "modal": PINNED_MODAL_SDK,
        "huggingface_hub": PINNED_HUGGINGFACE_HUB,
        "safetensors": PINNED_SAFETENSORS,
        "tokenizers": PINNED_TOKENIZERS,
        "numpy": PINNED_NUMPY,
        "torch": PINNED_TORCH,
        "torch_base": PINNED_TORCH_BASE,
        "cuda_index": TORCH_CUDA_INDEX,
    }


def reset_runtimes() -> None:
    global _cpu_runtime, _smoke_runtime, _image_runtime
    _cpu_runtime = None
    _smoke_runtime = None
    _image_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def attach_approved_configs(image: Any, *, copy: bool = True) -> Any:
    """Package approved configs + source — never credentials or authorizations."""
    root = repo_root()
    img = image.env(
        {
            "ROUTERINTERP_ROOT": REMOTE_ROOT,
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
    for rel in APPROVED_CONFIG_FILES:
        local = root / rel
        if not local.is_file():
            raise FileNotFoundError(f"required config missing: {local}")
        img = img.add_local_file(
            str(local),
            remote_path=f"{REMOTE_ROOT}/{rel}",
            copy=copy,
        )
    return img.add_local_python_source("routerinterp", copy=copy)


def _build_image(modal_module: Any) -> Any:
    packages = pytorch_image_packages()
    image = (
        modal_module.Image.debian_slim(python_version="3.11")
        .pip_install(
            f"torch=={PINNED_TORCH}",
            *packages,
            extra_index_url=TORCH_CUDA_INDEX,
        )
    )
    return attach_approved_configs(image)


def _models_volume(modal_module: Any) -> Any:
    return modal_module.Volume.from_name(MODELS_VOLUME, create_if_missing=False)


def write_execution_record(name: str, payload: dict[str, Any]) -> Path:
    """Promote a concluded record (runtime staging + execution_records)."""
    return promote_execution_record(name, payload)


def _failure_payload(
    *,
    operation: str,
    authorization: Authorization | None,
    git_sha: str | None,
    live_workspace: str | None,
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
        "workspace_id": live_workspace,
        "app_id": app_id,
        "error_type": type(error).__name__,
        "error": str(error),
        "watchdog_stages": list(watchdog.stages) if watchdog else [],
        "cancellation_evidence": stop_result,
        "credential_overrides": credential_profile_overrides(),
    }


def _persist_failure_evidence(
    name: str,
    payload: dict[str, Any],
) -> Path:
    """Always keep failure/app-id evidence outside the tree, then promote."""
    write_runtime_record(name, payload)
    return promote_execution_record(name, payload)


def _stop_fn(app: Any | None, *, app_id: str | None = None) -> dict[str, Any]:
    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(
            detail="T005-S0 stop_fn before app_id capture"
        )
    assert app_id is not None
    if app is None:
        return stop_and_verify_by_app_id(str(app_id))
    return stop_and_verify_app(app, app_id=str(app_id))


# --- Module-level remote job bodies (required by Modal registration) ---


def acquire_checkpoint_job() -> dict[str, Any]:
    """Download pinned Hub revision and verify full manifest."""
    from routerinterp.models.checkpoint import (
        build_fetch_plan,
        verify_local_checkpoint,
    )
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.models.retrieval import download_and_verify_checkpoint

    pins = load_huginn_pins()
    plan = build_fetch_plan(pins)
    dest = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    dest.mkdir(parents=True, exist_ok=True)
    result = download_and_verify_checkpoint(dest, pins=pins, plan=plan)
    verified = verify_local_checkpoint(dest, pins)
    if modal is not None:
        modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False).commit()
    return {
        "status": "verified",
        "artifact_dir": str(dest),
        "manifest_sha256": verified.get("manifest_sha256"),
        "download": result if isinstance(result, dict) else {"ok": True},
        "workspace_id": WORKSPACE_ID,
        "volume_committed": True,
        "manifest_verified": True,
    }


def l40s_smoke_job() -> dict[str, Any]:
    """Bounded L40S smoke — CUDA + BF16 + L40S required; no CPU fallback."""
    import torch

    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.models.pytorch_smoke import run_pytorch_smoke
    from routerinterp.models.schedule import HUGINN_500B_LOGICAL_LAYER_APPLICATIONS
    from routerinterp.runtime.load import load_huginn_from_artifact

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required for L40S smoke; CPU fallback is forbidden"
        )
    device_name = torch.cuda.get_device_name(0)
    if "L40S" not in device_name.upper():
        raise RuntimeError(
            f"required L40S hardware; found device {device_name!r}"
        )
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required on L40S smoke path")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    pins = load_huginn_pins()
    verified = verify_local_checkpoint(artifact, pins)
    model, meta = load_huginn_from_artifact(
        artifact,
        device=device,
        dtype=dtype,
        verify_manifest=True,
    )
    smoke = run_pytorch_smoke(
        model,
        device=device,
        dtype=dtype,
        expect_logical_layers=HUGINN_500B_LOGICAL_LAYER_APPLICATIONS,
    )
    if not smoke.passed:
        raise RuntimeError(
            "L40S smoke checks failed: "
            f"errors={smoke.errors!r} checks={smoke.checks!r}"
        )
    return {
        "workspace_id": WORKSPACE_ID,
        "load_meta": meta,
        "manifest_verified": True,
        "manifest_sha256": verified.get("manifest_sha256"),
        "device_name": device_name,
        "dtype": str(dtype),
        "cuda": True,
        "smoke": smoke.as_dict(),
        "limits": {
            "timeout_seconds": SMOKE_TIMEOUT_SECONDS,
            "retries": SMOKE_RETRIES,
            "max_containers": SMOKE_MAX_CONTAINERS,
            "gpu": SMOKE_GPU,
        },
    }


def image_probe_job() -> dict[str, Any]:
    """Prove pinned deps + approved model config are present in the image."""
    import tomllib

    import huggingface_hub
    import numpy
    import safetensors
    import tokenizers
    import torch

    root = Path(os.environ.get("ROUTERINTERP_ROOT", REMOTE_ROOT))
    model_path = root / "configs" / "model.toml"
    compute_path = root / "configs" / "compute.toml"
    if not model_path.is_file():
        raise RuntimeError(f"pinned model config missing: {model_path}")
    if not compute_path.is_file():
        raise RuntimeError(f"pinned compute config missing: {compute_path}")
    with model_path.open("rb") as handle:
        model_cfg = tomllib.load(handle)
    primary = model_cfg.get("primary") or {}
    if not primary.get("hub_revision") or not primary.get("manifest_sha256"):
        raise RuntimeError("model.toml missing hub_revision/manifest_sha256")

    require_approved_version(
        huggingface_hub.__version__,
        PINNED_HUGGINGFACE_HUB,
        label="huggingface_hub",
    )
    require_approved_version(
        safetensors.__version__, PINNED_SAFETENSORS, label="safetensors"
    )
    require_approved_version(
        tokenizers.__version__, PINNED_TOKENIZERS, label="tokenizers"
    )
    require_approved_version(numpy.__version__, PINNED_NUMPY, label="numpy")
    torch_ver = torch.__version__
    torch_base = torch_ver.split("+", 1)[0]
    if torch_base != PINNED_TORCH_BASE:
        raise RuntimeError(
            f"torch base {torch_base!r} != pinned {PINNED_TORCH_BASE!r}"
        )
    if "+cu124" not in torch_ver and torch_ver != PINNED_TORCH:
        raise RuntimeError(
            f"torch {torch_ver!r} is not the pinned CUDA wheel {PINNED_TORCH!r}"
        )

    return {
        "ok": True,
        "torch": torch_ver,
        "torch_exact": PINNED_TORCH,
        "safetensors": safetensors.__version__,
        "tokenizers": tokenizers.__version__,
        "numpy": numpy.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "model_hub_revision": primary.get("hub_revision"),
        "model_manifest_sha256": primary.get("manifest_sha256"),
        "configs_present": [str(model_path), str(compute_path)],
        "cuda_available": bool(torch.cuda.is_available()),
        "custom_cuda": False,
        "pinned": pinned_dependency_manifest(),
    }


def get_download_runtime() -> dict[str, Any]:
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    image = _build_image(modal)
    volume = _models_volume(modal)
    app = modal.App(name=DOWNLOAD_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=[
            modal.Secret.from_name(hf_secret_name(), required_keys=["HF_TOKEN"])
        ],
        **DOWNLOAD_KWARGS,
    )(acquire_checkpoint_job)
    _cpu_runtime = {
        "app": app,
        "image": image,
        "models_volume": volume,
        "acquire_checkpoint_job": registered,
        "function_qualname": acquire_checkpoint_job.__qualname__,
        "kind": "pytorch_download",
    }
    return _cpu_runtime


def get_smoke_runtime() -> dict[str, Any]:
    global _smoke_runtime
    if _smoke_runtime is not None:
        return _smoke_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    image = _build_image(modal)
    volume = _models_volume(modal)
    app = modal.App(name=SMOKE_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **SMOKE_KWARGS,
    )(l40s_smoke_job)
    _smoke_runtime = {
        "app": app,
        "image": image,
        "models_volume": volume,
        "l40s_smoke_job": registered,
        "function_qualname": l40s_smoke_job.__qualname__,
        "kind": "pytorch_l40s_smoke",
    }
    return _smoke_runtime


def get_image_runtime() -> dict[str, Any]:
    global _image_runtime
    if _image_runtime is not None:
        return _image_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    image = _build_image(modal)
    app = modal.App(name=IMAGE_APP_NAME)
    registered = app.function(image=image, **IMAGE_KWARGS)(image_probe_job)
    _image_runtime = {
        "app": app,
        "image": image,
        "image_probe_job": registered,
        "function_qualname": image_probe_job.__qualname__,
        "kind": "pytorch_image",
    }
    return _image_runtime


def construct_pipeline_locally() -> dict[str, Any]:
    """Construct Modal App / Image / Function objects without remote contact."""
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    version = getattr(modal, "__version__", None)
    if version != PINNED_MODAL_SDK:
        raise RuntimeError(
            f"expected modal=={PINNED_MODAL_SDK}, found {version!r}"
        )
    if SMOKE_KWARGS.get("timeout") != SMOKE_TIMEOUT_SECONDS:
        raise RuntimeError("smoke timeout drifted from enforceable 900s limit")
    if SMOKE_KWARGS.get("retries") != SMOKE_RETRIES:
        raise RuntimeError("smoke retries must be 0")
    if SMOKE_KWARGS.get("max_containers") != SMOKE_MAX_CONTAINERS:
        raise RuntimeError("smoke max_containers must be 1")
    if SMOKE_KWARGS.get("gpu") != SMOKE_GPU:
        raise RuntimeError("smoke GPU must be L40S")

    reset_runtimes()
    download = get_download_runtime()
    smoke = get_smoke_runtime()
    image = get_image_runtime()
    for runtime in (download, smoke, image):
        if "." in runtime["function_qualname"]:
            raise RuntimeError(
                f"job must be module-level; got {runtime['function_qualname']}"
            )
    return {
        "modal_sdk": PINNED_MODAL_SDK,
        "workspace_id": WORKSPACE_ID,
        "download_app": DOWNLOAD_APP_NAME,
        "smoke_app": SMOKE_APP_NAME,
        "image_app": IMAGE_APP_NAME,
        "download_function": download["function_qualname"],
        "smoke_function": smoke["function_qualname"],
        "image_function": image["function_qualname"],
        "download_kwargs": dict(DOWNLOAD_KWARGS),
        "smoke_kwargs": dict(SMOKE_KWARGS),
        "image_kwargs": dict(IMAGE_KWARGS),
        "packages": pytorch_image_packages(),
        "pinned": pinned_dependency_manifest(),
        "approved_config_files": list(APPROVED_CONFIG_FILES),
        "volume_name": MODELS_VOLUME,
        "independent_app_lifecycles": True,
        "authenticated": False,
        "remote_execution": False,
        "image_type": type(download["image"]).__name__,
        "volume_type": type(download["models_volume"]).__name__,
        "custom_cuda": False,
        "fa3": False,
    }


def volume_binding_plan() -> dict[str, Any]:
    return {
        "models": MODELS_VOLUME,
        "mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "create_api": "modal.Volume.objects.create",
        "verify_api": "Volume.hydrate + Volume.info",
        "create_if_missing_default": False,
        "workspace_id": WORKSPACE_ID,
        "create_requires_active_authorization": True,
        "created": False,
    }


def secret_binding_plan() -> dict[str, Any]:
    return {
        "modal_secret_name": hf_secret_name(),
        "env_var": "HF_TOKEN",
        "download_only": True,
        "smoke_job_receives_hf_token": False,
        "never_log_or_print_token": True,
        "required_keys": ["HF_TOKEN"],
        "configurable_env": "ROUTERINTERP_HF_SECRET_NAME",
    }


def create_volumes_verified(
    modal_module: Any | None = None,
    *,
    names: tuple[str, ...] = (MODELS_VOLUME,),
) -> dict[str, Any]:
    """Create volumes via the supported SDK API and verify by hydration."""
    mod = modal_module or modal
    if mod is None:
        raise RuntimeError("modal SDK is not installed")
    create_sig = inspect.signature(mod.Volume.objects.create)
    if "name" not in create_sig.parameters:
        raise RuntimeError("unexpected Volume.objects.create signature")
    verified: list[dict[str, Any]] = []
    for name in names:
        mod.Volume.objects.create(name, allow_existing=True)
        handle = mod.Volume.from_name(name, create_if_missing=False)
        handle.hydrate()
        info = handle.info()
        verified.append(
            {
                "name": getattr(info, "name", None) or name,
                "created_at": str(getattr(info, "created_at", "")),
                "hydrated": True,
            }
        )
    return {"operation": "volume_create", "volumes": verified}


def resource_specs() -> dict[str, ResourceSpec]:
    return {
        "volume_create": VOLUME_CREATE_SPEC,
        "image_create": IMAGE_CREATE_SPEC,
        "checkpoint_download": DOWNLOAD_SPEC,
        "l40s_smoke": SMOKE_SPEC,
    }


def pipeline_inventory() -> dict[str, Any]:
    """Local-auditable description of the executable pipeline (no remote calls)."""
    proposed = [
        r for r in load_approvals() if r.task_id == TASK_ID
    ]
    return {
        "runtime": "minimal_pytorch_safetensors_tokenizers",
        "custom_cuda": False,
        "fa3": False,
        "xllm_extension": False,
        "workspace_id": WORKSPACE_ID,
        "task_id": TASK_ID,
        "volume": MODELS_VOLUME,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "campaign_cap_usd": CAMPAIGN_CAP_USD,
        "operation_run_ids": dict(OPERATION_RUN_IDS),
        "apps": {
            "download": DOWNLOAD_APP_NAME,
            "smoke": SMOKE_APP_NAME,
            "image": IMAGE_APP_NAME,
            "independent_lifecycles": True,
        },
        "smoke_limits": {
            "timeout_seconds": SMOKE_TIMEOUT_SECONDS,
            "startup_timeout_seconds": SMOKE_STARTUP_TIMEOUT_SECONDS,
            "retries": SMOKE_RETRIES,
            "max_containers": SMOKE_MAX_CONTAINERS,
            "min_containers": SMOKE_MIN_CONTAINERS,
            "scaledown_window_seconds": SMOKE_SCALEDOWN_WINDOW,
            "gpu": SMOKE_GPU,
            "cpu_fallback": False,
            "require_bf16": True,
            "require_cuda": True,
        },
        "pinned": pinned_dependency_manifest(),
        "approved_config_files": list(APPROVED_CONFIG_FILES),
        "specs": {k: v.__dict__ for k, v in resource_specs().items()},
        "volume_binding": volume_binding_plan(),
        "secret_binding": secret_binding_plan(),
        "cost_plan": t005s0_cost_plan(),
        "launched": False,
        "authorizations_activated": any(is_activatable(r) for r in proposed),
    }


def _guarded_app_remote(
    *,
    operation: str,
    authorization: Authorization,
    spec: ResourceSpec,
    estimated: float,
    live_workspace: str,
    git_sha: str,
    runtime: dict[str, Any],
    remote_callable: Any,
    hydrate_volumes: bool,
    watchdog: AggregateWatchdog | None = None,
    app_holder: dict[str, Any] | None = None,
    manage_watchdog: bool = True,
) -> dict[str, Any]:
    """Invoke remote under an aggregate watchdog (armed before app.run)."""
    app = runtime["app"]
    holder = app_holder if app_holder is not None else {"app": app, "app_id": None}
    holder["app"] = app
    active_watchdog = watchdog
    poller = None
    if active_watchdog is None:
        active_watchdog = AggregateWatchdog(
            limit_seconds=aggregate_watchdog_seconds(spec),
            stop_fn=lambda: _stop_fn(
                holder["app"], app_id=holder.get("app_id")
            ),
        )
        active_watchdog.start()
        if manage_watchdog:
            poller = active_watchdog.start_background_poller(interval_seconds=5.0)
            active_watchdog.mark_stage("watchdog_armed_pre_remote")
    try:
        # Stage progress outside the working tree during execution.
        write_runtime_record(
            f"t005s0_{operation}_inflight.json",
            {
                "status": "inflight",
                "operation": operation,
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "workspace_id": live_workspace,
                "app_id": holder.get("app_id"),
            },
        )
        active_watchdog.raise_if_failed()
        if hydrate_volumes:
            volume = runtime.get("models_volume")
            if volume is not None:
                volume.hydrate()
                volume.info()
            active_watchdog.mark_stage("volumes_hydrated")
        active_watchdog.mark_stage("pre_app_run")
        active_watchdog.raise_if_failed()
        with app.run():
            captured_id = getattr(app, "app_id", None)
            if captured_id:
                holder["app_id"] = str(captured_id)
                write_runtime_record(
                    f"t005s0_{operation}_inflight.json",
                    {
                        "status": "inflight",
                        "operation": operation,
                        "run_id": authorization.run_id,
                        "git_commit_sha": git_sha,
                        "workspace_id": live_workspace,
                        "app_id": holder.get("app_id"),
                    },
                )
            active_watchdog.mark_stage(
                "app_started", detail=str(holder.get("app_id"))
            )
            active_watchdog.raise_if_failed()
            remote_result = remote_callable.remote()
            active_watchdog.mark_stage("remote_complete")
            payload = {
                "status": "ok",
                "operation": operation,
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "estimated_cost_usd": estimated,
                "workspace_id": live_workspace,
                "app_id": holder.get("app_id"),
                "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
                "watchdog_stages": list(active_watchdog.stages),
                "result": remote_result,
            }
            if operation == "checkpoint_download":
                result = remote_result if isinstance(remote_result, dict) else {}
                write_checkpoint_success_record(
                    {
                        "status": result.get("status", "verified"),
                        "manifest_verified": bool(
                            result.get("manifest_verified", True)
                        ),
                        "manifest_sha256": result.get("manifest_sha256"),
                        "run_id": authorization.run_id,
                        "git_commit_sha": git_sha,
                        "workspace_id": live_workspace,
                        "app_id": holder.get("app_id"),
                        "artifact_dir": result.get("artifact_dir"),
                    }
                )
            write_execution_record(
                f"t005s0_{operation}_result.json", payload
            )
            return payload
    except BaseException as exc:
        _persist_failure_evidence(
            f"t005s0_{operation}_failure.json",
            _failure_payload(
                operation=operation,
                authorization=authorization,
                git_sha=git_sha,
                live_workspace=live_workspace,
                app_holder=holder,
                watchdog=active_watchdog,
                error=exc,
            ),
        )
        raise
    finally:
        if manage_watchdog and poller is not None:
            active_watchdog.stop_background_poller(poller)
            active_watchdog.raise_if_failed()


def execute_volume_create(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    modal_module: Any | None = None,
    identity_fn: Any | None = None,
) -> dict[str, Any]:
    """Consume authorization, then create+verify the models volume."""
    require_active_or_explain(authorization.run_id)
    git_sha = _git_sha()  # Clean provenance before ledger consumption.
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    live_ws: str | None = None
    spec = VOLUME_CREATE_SPEC
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(spec),
        stop_fn=lambda: _stop_fn(
            app_holder["app"], app_id=app_holder.get("app_id")
        ),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        write_runtime_record(
            "t005s0_volume_create_inflight.json",
            {
                "status": "inflight",
                "operation": "volume_create",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
            },
        )
        spec, estimated, live_ws = consume_authorization(
            "volume_create",
            authorization,
            requested_spec=requested_spec,
            identity_fn=identity_fn,
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        watchdog.raise_if_failed()
        result = create_volumes_verified(modal_module)
        result.update(
            {
                "status": "ok",
                "estimated_cost_usd": estimated,
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "workspace_id": live_ws,
                "watchdog_stages": list(watchdog.stages),
                "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
                "credential_overrides": credential_profile_overrides(),
            }
        )
        write_execution_record("t005s0_volume_create_result.json", result)
        return result
    except BaseException as exc:
        _persist_failure_evidence(
            "t005s0_volume_create_failure.json",
            _failure_payload(
                operation="volume_create",
                authorization=authorization,
                git_sha=git_sha,
                live_workspace=live_ws,
                app_holder=app_holder,
                watchdog=watchdog,
                error=exc,
            ),
        )
        raise
    finally:
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()


def execute_image_create(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    identity_fn: Any | None = None,
) -> dict[str, Any]:
    """Consume authorization, then build/probe the standard PyTorch image."""
    require_active_or_explain(authorization.run_id)
    git_sha = _git_sha()  # Clean provenance before ledger consumption.
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    live_ws: str | None = None
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(IMAGE_CREATE_SPEC),
        stop_fn=lambda: _stop_fn(
            app_holder["app"], app_id=app_holder.get("app_id")
        ),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        write_runtime_record(
            "t005s0_image_create_inflight.json",
            {
                "status": "inflight",
                "operation": "image_create",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
            },
        )
        spec, estimated, live_ws = consume_authorization(
            "image_create",
            authorization,
            requested_spec=requested_spec,
            identity_fn=identity_fn,
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_image_runtime()
        app = runtime["app"]
        app_holder["app"] = app
        image = runtime["image"]
        watchdog.mark_stage("pre_app_run")
        watchdog.raise_if_failed()
        with app.run():
            captured_id = getattr(app, "app_id", None)
            if captured_id:
                app_holder["app_id"] = str(captured_id)
                write_runtime_record(
                    "t005s0_image_create_inflight.json",
                    {
                        "status": "inflight",
                        "operation": "image_create",
                        "run_id": authorization.run_id,
                        "git_commit_sha": git_sha,
                        "app_id": app_holder.get("app_id"),
                        "workspace_id": live_ws,
                    },
                )
            watchdog.mark_stage(
                "app_started", detail=str(app_holder.get("app_id"))
            )
            built = image.build(app)
            image_id = getattr(built, "object_id", None) or getattr(
                built, "image_id", None
            )
            watchdog.mark_stage("image_build_complete", detail=str(image_id))
            probe = runtime["image_probe_job"].remote()
            if not probe.get("ok"):
                raise RuntimeError(f"image probe failed: {probe!r}")
            watchdog.mark_stage("image_probe_complete")
            payload = {
                "status": "ok",
                "operation": "image_create",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "estimated_cost_usd": estimated,
                "workspace_id": live_ws,
                "app_id": app_holder.get("app_id"),
                "image_id": str(image_id) if image_id else None,
                "probe": probe,
                "pinned": pinned_dependency_manifest(),
                "approved_config_files": list(APPROVED_CONFIG_FILES),
                "watchdog_stages": list(watchdog.stages),
                "aggregate_watchdog_seconds": aggregate_watchdog_seconds(spec),
                "credential_overrides": credential_profile_overrides(),
            }
            write_execution_record("t005s0_image_create_result.json", payload)
            return payload
    except BaseException as exc:
        _persist_failure_evidence(
            "t005s0_image_create_failure.json",
            _failure_payload(
                operation="image_create",
                authorization=authorization,
                git_sha=git_sha,
                live_workspace=live_ws,
                app_holder=app_holder,
                watchdog=watchdog,
                error=exc,
            ),
        )
        raise
    finally:
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()


def execute_checkpoint_download(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    identity_fn: Any | None = None,
) -> dict[str, Any]:
    """Consume authorization, then run pinned checkpoint download+verify."""
    require_active_or_explain(authorization.run_id)
    git_sha = _git_sha()  # Clean provenance before ledger consumption.
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    live_ws: str | None = None
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(DOWNLOAD_SPEC),
        stop_fn=lambda: _stop_fn(
            app_holder["app"], app_id=app_holder.get("app_id")
        ),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        write_runtime_record(
            "t005s0_checkpoint_download_inflight.json",
            {
                "status": "inflight",
                "operation": "checkpoint_download",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
            },
        )
        spec, estimated, live_ws = consume_authorization(
            "checkpoint_download",
            authorization,
            requested_spec=requested_spec,
            identity_fn=identity_fn,
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_download_runtime()
        app_holder["app"] = runtime["app"]
        return _guarded_app_remote(
            operation="checkpoint_download",
            authorization=authorization,
            spec=spec,
            estimated=estimated,
            live_workspace=live_ws,
            git_sha=git_sha,
            runtime=runtime,
            remote_callable=runtime["acquire_checkpoint_job"],
            hydrate_volumes=True,
            watchdog=watchdog,
            app_holder=app_holder,
            manage_watchdog=False,
        )
    except BaseException as exc:
        _persist_failure_evidence(
            "t005s0_checkpoint_download_failure.json",
            _failure_payload(
                operation="checkpoint_download",
                authorization=authorization,
                git_sha=git_sha,
                live_workspace=live_ws,
                app_holder=app_holder,
                watchdog=watchdog,
                error=exc,
            ),
        )
        raise
    finally:
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()


def execute_l40s_smoke(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    identity_fn: Any | None = None,
) -> dict[str, Any]:
    """Consume authorization only after verified checkpoint success record."""
    require_active_or_explain(authorization.run_id)
    assert_checkpoint_acquired()
    git_sha = _git_sha()  # Clean provenance before ledger consumption.
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    live_ws: str | None = None
    watchdog = AggregateWatchdog(
        limit_seconds=aggregate_watchdog_seconds(SMOKE_SPEC),
        stop_fn=lambda: _stop_fn(
            app_holder["app"], app_id=app_holder.get("app_id")
        ),
    )
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        write_runtime_record(
            "t005s0_l40s_smoke_inflight.json",
            {
                "status": "inflight",
                "operation": "l40s_smoke",
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
            },
        )
        spec, estimated, live_ws = consume_authorization(
            "l40s_smoke",
            authorization,
            requested_spec=requested_spec,
            identity_fn=identity_fn,
        )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        runtime = get_smoke_runtime()
        app_holder["app"] = runtime["app"]
        return _guarded_app_remote(
            operation="l40s_smoke",
            authorization=authorization,
            spec=spec,
            estimated=estimated,
            live_workspace=live_ws,
            git_sha=git_sha,
            runtime=runtime,
            remote_callable=runtime["l40s_smoke_job"],
            hydrate_volumes=True,
            watchdog=watchdog,
            app_holder=app_holder,
            manage_watchdog=False,
        )
    except BaseException as exc:
        _persist_failure_evidence(
            "t005s0_l40s_smoke_failure.json",
            _failure_payload(
                operation="l40s_smoke",
                authorization=authorization,
                git_sha=git_sha,
                live_workspace=live_ws,
                app_holder=app_holder,
                watchdog=watchdog,
                error=exc,
            ),
        )
        raise
    finally:
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()


# Keep a fail-closed lookup helper for prepare-only CLI introspection.
def require_active_or_explain(run_id: str) -> None:
    records = load_approvals()
    try:
        lookup_approval(TASK_ID, run_id, records=records)
    except PreflightError:
        matches = [
            r for r in records if r.task_id == TASK_ID and r.run_id == run_id
        ]
        if matches and not is_activatable(matches[0]):
            raise PreflightError(
                f"T005-S0 authorization {run_id!r} is not active "
                f"(status={matches[0].status!r}, disabled={matches[0].disabled}); "
                "do not launch until activated after independent audit"
            ) from None
        raise
