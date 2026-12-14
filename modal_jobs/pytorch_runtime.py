"""Executable Modal pipeline for minimal PyTorch Huginn runtime (T005-S0).

Standard PyTorch + safetensors + tokenizers only. No custom CUDA / FA3 /
xllm_extension compilation.

Importing this module does **not** download weights, create volumes, or launch
jobs. Remote entrypoints must go through guarded execute_* helpers after
authorization is activated (status=active). T005-S0 prepares the pipeline only.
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
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.s0_estimate import (
    CAMPAIGN_CAP_USD,
    checkpoint_download_spec,
    image_create_spec,
    l40s_smoke_spec,
    t005s0_cost_plan,
    volume_create_spec,
)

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
# Verified ronithworks secret name (value never logged). Override via env.
DEFAULT_RONITHWORKS_HF_SECRET = "hf-token"
WORKSPACE_ID = "ronithworks"
TASK_ID = "T005-S0"

SMOKE_TIMEOUT_SECONDS = 900
SMOKE_STARTUP_TIMEOUT_SECONDS = 300
SMOKE_RETRIES = 0
SMOKE_MAX_CONTAINERS = 1
SMOKE_MIN_CONTAINERS = 0
SMOKE_SCALEDOWN_WINDOW = 10
SMOKE_GPU = "L40S"

DOWNLOAD_SPEC = checkpoint_download_spec()
VOLUME_CREATE_SPEC = volume_create_spec()
SMOKE_SPEC = l40s_smoke_spec()
IMAGE_CREATE_SPEC = image_create_spec()

DOWNLOAD_KWARGS = function_kwargs_from_spec(DOWNLOAD_SPEC)
SMOKE_KWARGS = function_kwargs_from_spec(SMOKE_SPEC)
IMAGE_KWARGS = function_kwargs_from_spec(IMAGE_CREATE_SPEC)

OPERATION_RUN_IDS = {
    "volume_create": "T005-S0-volume-create",
    "image_create": "T005-S0-image-create",
    "checkpoint_download": "T005-S0-checkpoint-download",
    "l40s_smoke": "T005-S0-l40s-smoke",
    "total": "T005-S0-total",
}

_cpu_runtime: dict[str, Any] | None = None
_smoke_runtime: dict[str, Any] | None = None
_image_runtime: dict[str, Any] | None = None


def hf_secret_name() -> str:
    return os.environ.get(
        "ROUTERINTERP_HF_SECRET_NAME", DEFAULT_RONITHWORKS_HF_SECRET
    )


def pytorch_image_packages() -> list[str]:
    """Package list for the executable image (no custom CUDA)."""
    return [
        "torch",
        "safetensors",
        "tokenizers",
        "huggingface_hub",
        "numpy",
    ]


def reset_runtimes() -> None:
    global _cpu_runtime, _smoke_runtime, _image_runtime
    _cpu_runtime = None
    _smoke_runtime = None
    _image_runtime = None


def _require_active_authorization(run_id: str) -> None:
    """Fail closed: proposed/disabled rows cannot launch."""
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
                "prepare-only — do not launch"
            ) from None
        raise


def _build_image(modal_module: Any) -> Any:
    packages = pytorch_image_packages()
    return (
        modal_module.Image.debian_slim(python_version="3.11")
        .pip_install(
            *packages,
            extra_index_url="https://download.pytorch.org/whl/cu124",
        )
        .add_local_python_source("routerinterp")
    )


def _models_volume(modal_module: Any) -> Any:
    return modal_module.Volume.from_name(MODELS_VOLUME, create_if_missing=False)


# --- Module-level remote job bodies (required by Modal registration) ---


def acquire_checkpoint_job() -> dict[str, Any]:
    """Download pinned Hub revision and verify full manifest (future launch)."""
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
    }


def l40s_smoke_job() -> dict[str, Any]:
    """Bounded L40S smoke using minimal PyTorch runtime (future launch)."""
    import torch

    from routerinterp.models.pytorch_smoke import run_pytorch_smoke
    from routerinterp.runtime.load import load_huginn_from_artifact

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    model, meta = load_huginn_from_artifact(
        artifact,
        device=device,
        dtype=torch.bfloat16,
        verify_manifest=True,
    )
    smoke = run_pytorch_smoke(model, device=device, dtype=torch.bfloat16)
    return {
        "workspace_id": WORKSPACE_ID,
        "load_meta": meta,
        "smoke": smoke.as_dict(),
        "limits": {
            "timeout_seconds": SMOKE_TIMEOUT_SECONDS,
            "retries": SMOKE_RETRIES,
            "max_containers": SMOKE_MAX_CONTAINERS,
            "gpu": SMOKE_GPU,
        },
    }


def image_probe_job() -> dict[str, Any]:
    """Prove the standard PyTorch image imports (future launch)."""
    import numpy
    import safetensors
    import tokenizers
    import torch

    return {
        "torch": torch.__version__,
        "safetensors": safetensors.__version__,
        "tokenizers": getattr(tokenizers, "__version__", None),
        "numpy": numpy.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "custom_cuda": False,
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
    """Construct Modal App / Image / Function objects without remote contact.

    Uses the real Modal SDK when installed. Does not hydrate volumes, download
    weights, build remote images, or invoke remotes.
    """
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
        },
        "specs": {k: v.__dict__ for k, v in resource_specs().items()},
        "volume_binding": volume_binding_plan(),
        "secret_binding": secret_binding_plan(),
        "cost_plan": t005s0_cost_plan(),
        "launched": False,
        "authorizations_activated": False,
    }


def execute_volume_create(authorization: Authorization) -> dict[str, Any]:
    """Guarded volume create — blocked while T005-S0 rows remain proposed."""
    _require_active_authorization(authorization.run_id)
    raise PreflightError(
        "execute_volume_create reached active auth path; "
        "T005-S0 must not launch during prepare-only"
    )


def execute_checkpoint_download(authorization: Authorization) -> dict[str, Any]:
    _require_active_authorization(authorization.run_id)
    raise PreflightError(
        "execute_checkpoint_download reached active auth path; "
        "T005-S0 must not launch during prepare-only"
    )


def execute_l40s_smoke(authorization: Authorization) -> dict[str, Any]:
    _require_active_authorization(authorization.run_id)
    raise PreflightError(
        "execute_l40s_smoke reached active auth path; "
        "T005-S0 must not launch during prepare-only"
    )


def execute_image_create(authorization: Authorization) -> dict[str, Any]:
    _require_active_authorization(authorization.run_id)
    raise PreflightError(
        "execute_image_create reached active auth path; "
        "T005-S0 must not launch during prepare-only"
    )
