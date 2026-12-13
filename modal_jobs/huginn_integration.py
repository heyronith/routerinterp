"""Guarded Huginn integration job definitions for T005-B (not executed in T005-A).

Importing this module does not download weights, build images, create volumes,
or contact Modal. Remote submission must go through ``submit_*`` helpers, which
call ``guarded_remote`` / preflight first.

CPU-first download+verify and H100 smoke are separate functions with matching
``ResourceSpec`` objects used by both Modal kwargs and local dry-run estimates.
"""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import (
    Authorization,
    ResourceSpec,
    function_kwargs_from_spec,
    guarded_remote,
)
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_HF_SECRET_NAME,
    DEFAULT_MODELS_VOLUME,
    build_fetch_plan,
    plan_as_dict,
)
from routerinterp.models.estimate import (
    download_resource_spec,
    smoke_resource_spec,
    t005b_cost_plan,
)
from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.smoke import acceptance_criteria_dict

APP_NAME = "routerinterp-huginn"
PINNED_MODAL_SDK = "1.7.0"
HF_SECRET_NAME = DEFAULT_HF_SECRET_NAME
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"

# Captured at construction — must match Modal @app.function kwargs.
DOWNLOAD_SPEC: ResourceSpec = download_resource_spec()
SMOKE_SPEC: ResourceSpec = smoke_resource_spec()
DOWNLOAD_KWARGS: dict[str, Any] = function_kwargs_from_spec(DOWNLOAD_SPEC)
SMOKE_KWARGS: dict[str, Any] = function_kwargs_from_spec(SMOKE_SPEC)


def image_recipe() -> dict[str, Any]:
    """Declarative image recipe. Building requires separate authorization."""
    pins = load_huginn_pins()
    return {
        "python_version": "3.12",
        "cuda_base": "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04",
        "pytorch": "2.11.0+cu128",
        "flash_attention": "3.0.0",
        "xllm_commit": pins.code_commit,
        "env": {
            "ENABLE_FLASH_ATTENTION_3": "true",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TORCH_CUDA_ARCH_LIST": "9.0",
        },
        "build_authorized": False,
        "note": "Do not call modal.Image.build / modal deploy during T005-A.",
    }


def volume_binding_plan() -> dict[str, Any]:
    """Volume attachment plan. create_if_missing must stay false until authorized."""
    return {
        "name": MODELS_VOLUME,
        "mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "create_if_missing": False,
        "creation_requires_authorization": True,
    }


def secret_binding_plan() -> dict[str, Any]:
    return {
        "modal_secret_name": HF_SECRET_NAME,
        "env_var": "HF_TOKEN",
        "verify_before_execution": True,
        "never_log_or_print_token": True,
        "note": (
            "Reuse existing Hugging Face Modal Secret if present. "
            "Verify the secret exists and exposes HF_TOKEN before T005-B; "
            "never log the token value."
        ),
    }


try:
    import modal
except ImportError:  # pragma: no cover - CI installs modal via [dev]
    modal = None  # type: ignore[assignment]
    app = None
    download_and_verify_checkpoint = None
    huginn_smoke_test = None
else:
    # Image object is constructed locally on import (like the CPU app). Building
    # the remote image requires a later authorized Modal invocation — not T005-A.
    huginn_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface_hub>=0.24", "hf_transfer")
        .env(
            {
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "ENABLE_FLASH_ATTENTION_3": "true",
            }
        )
    )
    # Full CUDA/xLLM/FA3 image is specified in configs/xllm_dependencies.toml;
    # the slim image above is only a placeholder for the CPU download path.
    # The H100 smoke function must use the authorized heavyweight image in T005-B
    # after a separately authorized image build.
    app = modal.App(name=APP_NAME, image=huginn_image)

    @app.function(**DOWNLOAD_KWARGS)
    def download_and_verify_checkpoint() -> dict[str, Any]:
        """CPU download + integrity verify into the models volume (T005-B only).

        Implementation body is intentionally inert until authorization + volume
        + secret wiring are completed in the authorized execution task. Calling
        this remotely without going through ``submit_download`` is unsupported.
        """
        return {
            "status": "not_executed_in_t005a",
            "note": "Authorized T005-B must implement HF snapshot_download + verify.",
        }

    @app.function(**SMOKE_KWARGS)
    def huginn_smoke_test() -> dict[str, Any]:
        """H100 native smoke test (T005-B only). Inert body in T005-A."""
        return {
            "status": "not_executed_in_t005a",
            "acceptance": acceptance_criteria_dict(),
        }


def resource_specs() -> dict[str, ResourceSpec]:
    return {"download": DOWNLOAD_SPEC, "smoke": SMOKE_SPEC}


def assert_function_kwargs_match_specs() -> None:
    """Guard against Modal kwargs drifting from approved ResourceSpec objects."""
    if function_kwargs_from_spec(DOWNLOAD_SPEC) != DOWNLOAD_KWARGS:
        raise RuntimeError("download function kwargs drifted from DOWNLOAD_SPEC")
    if function_kwargs_from_spec(SMOKE_SPEC) != SMOKE_KWARGS:
        raise RuntimeError("smoke function kwargs drifted from SMOKE_SPEC")
    if DOWNLOAD_KWARGS.get("gpu") is not None:
        raise RuntimeError("download job must be CPU-only")
    if SMOKE_KWARGS.get("gpu") != "H100":
        raise RuntimeError("smoke job must request H100")
    if DOWNLOAD_KWARGS.get("retries") != 0 or SMOKE_KWARGS.get("retries") != 0:
        raise RuntimeError("retries must be 0")
    if (
        DOWNLOAD_KWARGS.get("max_containers") != 1
        or SMOKE_KWARGS.get("max_containers") != 1
    ):
        raise RuntimeError("max_containers must be 1")


def submit_download(
    authorization: Authorization,
    spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> Any:
    if download_and_verify_checkpoint is None:
        raise RuntimeError("modal SDK is not installed")
    requested = spec or DOWNLOAD_SPEC
    return guarded_remote(
        download_and_verify_checkpoint.remote,
        authorization,
        requested,
        application_spec=DOWNLOAD_SPEC,
        **kwargs,
    )


def submit_smoke(
    authorization: Authorization,
    spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> Any:
    if huginn_smoke_test is None:
        raise RuntimeError("modal SDK is not installed")
    requested = spec or SMOKE_SPEC
    return guarded_remote(
        huginn_smoke_test.remote,
        authorization,
        requested,
        application_spec=SMOKE_SPEC,
        **kwargs,
    )


def integration_plan() -> dict[str, Any]:
    assert_function_kwargs_match_specs()
    return {
        "app_name": APP_NAME,
        "pinned_modal_sdk": PINNED_MODAL_SDK,
        "image_recipe": image_recipe(),
        "volume": volume_binding_plan(),
        "secret": secret_binding_plan(),
        "fetch_plan": plan_as_dict(build_fetch_plan()),
        "download_kwargs": DOWNLOAD_KWARGS,
        "smoke_kwargs": SMOKE_KWARGS,
        "cost_plan": t005b_cost_plan(),
        "authorizations_remain_empty": True,
        "executed": False,
    }
