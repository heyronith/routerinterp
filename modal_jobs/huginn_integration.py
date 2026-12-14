"""Guarded Huginn integration jobs for authorized T005-B execution.

Importing this module does not download weights, build images, create volumes,
or contact Modal. Billable lifecycle actions must go through
``routerinterp.execution.lifecycle.run_authorized`` / the ``submit_*`` helpers,
which validate authorization and consume the run reservation first.

CPU download and H100 smoke function bodies are real implementations. They are
still not invoked remotely during T005-A-R1.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import (
    Authorization,
    ResourceSpec,
    function_kwargs_from_spec,
)
from routerinterp.execution.lifecycle import run_authorized
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_HF_SECRET_NAME,
    DEFAULT_MODELS_VOLUME,
    build_fetch_plan,
    plan_as_dict,
)
from routerinterp.models.estimate import (
    download_resource_spec,
    image_build_resource_spec,
    smoke_resource_spec,
    t005b_cost_plan,
    volume_create_resource_spec,
)
from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.retrieval import PINNED_HUGGINGFACE_HUB
from routerinterp.models.retrieval import (
    download_and_verify_checkpoint as run_checkpoint_download,
)
from routerinterp.models.smoke import execute_smoke_suite

APP_NAME = "routerinterp-huginn"
PINNED_MODAL_SDK = "1.7.0"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACTS_VOLUME = "routerinterp-artifacts"
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
ARTIFACTS_MOUNT = "/artifacts"
FA3_COMMIT = "e2743ab5b3803bb672b16437ba98a3b1d4576c50"
XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"

DOWNLOAD_SPEC: ResourceSpec = download_resource_spec()
SMOKE_SPEC: ResourceSpec = smoke_resource_spec()
IMAGE_BUILD_SPEC: ResourceSpec = image_build_resource_spec()
VOLUME_CREATE_SPEC: ResourceSpec = volume_create_resource_spec()
DOWNLOAD_KWARGS: dict[str, Any] = function_kwargs_from_spec(DOWNLOAD_SPEC)
SMOKE_KWARGS: dict[str, Any] = function_kwargs_from_spec(SMOKE_SPEC)


def hf_secret_name() -> str:
    return os.environ.get("ROUTERINTERP_HF_SECRET_NAME", DEFAULT_HF_SECRET_NAME)


def artifact_dir_on_volume() -> Path:
    return Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR


def image_recipe() -> dict[str, Any]:
    pins = load_huginn_pins()
    return {
        "python_version": "3.12",
        "cuda_base": "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04",
        "pytorch": "2.11.0+cu128",
        "pytorch_index_url": "https://download.pytorch.org/whl/cu128",
        "flash_attention": {
            "package": "flash_attn_3",
            "version": "3.0.0",
            "repo": "https://github.com/Dao-AILab/flash-attention",
            "commit": FA3_COMMIT,
            "subdirectory": "hopper",
            "install": (
                "pip install --no-build-isolation "
                f'"git+https://github.com/Dao-AILab/flash-attention.git@'
                f'{FA3_COMMIT}#subdirectory=hopper"'
            ),
        },
        "xllm_loop": {
            "repo": "https://github.com/ifm-ai/xllm-loop",
            "commit": pins.code_commit,
            "native_loader": pins.loader,
        },
        "huggingface_hub": PINNED_HUGGINGFACE_HUB,
        "env": {
            "ENABLE_FLASH_ATTENTION_3": "true",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TORCH_CUDA_ARCH_LIST": "9.0",
        },
        "build_authorized": False,
        "build_risks": [
            "FA3 hopper CUDA extension compile time/failure on Modal builders",
            "xLLM xllm_extension CUDA compile (many kernels; needs devel image)",
            "Image build wall-clock cannot be bounded reliably before execution",
            "PyTorch must install from cu128 index (PyPI default is CUDA 13.0)",
        ],
    }


def volume_binding_plan() -> dict[str, Any]:
    return {
        "name": MODELS_VOLUME,
        "mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "create_if_missing": False,
        "creation_requires_authorization": True,
    }


def secret_binding_plan() -> dict[str, Any]:
    return {
        "modal_secret_name": hf_secret_name(),
        "env_var": "HF_TOKEN",
        "configurable_via": "ROUTERINTERP_HF_SECRET_NAME",
        "verify_before_execution": True,
        "never_log_or_print_token": True,
        "required_keys": ["HF_TOKEN"],
    }


def build_download_image(modal_module: Any) -> Any:
    return (
        modal_module.Image.debian_slim(python_version="3.12")
        .pip_install(
            f"huggingface_hub=={PINNED_HUGGINGFACE_HUB}",
            "hf_xet",
        )
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "ENABLE_FLASH_ATTENTION_3": "true",
            }
        )
        .add_local_python_source("routerinterp")
    )


def build_gpu_image(modal_module: Any) -> Any:
    """Actual CUDA / PyTorch / FA3 / xLLM image definition (not built on import)."""
    pins = load_huginn_pins()
    fa3_url = (
        "git+https://github.com/Dao-AILab/flash-attention.git@"
        f"{FA3_COMMIT}#subdirectory=hopper"
    )
    return (
        modal_module.Image.from_registry(
            "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04",
            add_python="3.12",
        )
        .apt_install(
            "git",
            "build-essential",
            "ninja-build",
            "cmake",
            "pkg-config",
            "ca-certificates",
        )
        .pip_install(
            "torch==2.11.0",
            index_url="https://download.pytorch.org/whl/cu128",
        )
        .pip_install(
            f"huggingface_hub=={PINNED_HUGGINGFACE_HUB}",
            "hf_xet",
            "safetensors",
            "einops",
            "sentencepiece",
            "tiktoken==0.8.0",
            "typeguard>=4.5.0",
            "tqdm",
            "fire",
            "blobfile",
            "pyarrow",
            "transformers",
            "nvidia-ml-py",
        )
        .run_commands(
            "python -m pip install --no-build-isolation "
            f'"{fa3_url}"',
            f"git clone https://github.com/ifm-ai/xllm-loop.git /opt/xllm-loop"
            f" && cd /opt/xllm-loop && git checkout {pins.code_commit}"
            " && python -m pip install -r requirements.txt"
            " && python -m pip install -e . --no-build-isolation"
            " --config-settings editable_mode=compat",
            env={
                "TORCH_CUDA_ARCH_LIST": "9.0",
                "MAX_JOBS": "4",
                "ENABLE_FLASH_ATTENTION_3": "true",
            },
        )
        .env(
            {
                "ENABLE_FLASH_ATTENTION_3": "true",
                "HF_XET_HIGH_PERFORMANCE": "1",
                "TORCH_CUDA_ARCH_LIST": "9.0",
                "PYTHONPATH": "/opt/xllm-loop:${PYTHONPATH}",
                "XLLM_REPO_ROOT": "/opt/xllm-loop",
            }
        )
        .add_local_python_source("routerinterp")
    )


try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]
    app = None
    download_image = None
    gpu_image = None
    models_volume = None
    artifacts_volume = None
    download_and_verify_checkpoint_job = None
    huginn_smoke_test = None
else:
    download_image = build_download_image(modal)
    gpu_image = build_gpu_image(modal)
    # Handles only — create_if_missing stays False until authorized volume_create.
    models_volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    artifacts_volume = modal.Volume.from_name(
        ARTIFACTS_VOLUME, create_if_missing=False
    )
    app = modal.App(name=APP_NAME)

    @app.function(
        image=download_image,
        volumes={VOLUME_MOUNT: models_volume},
        secrets=[
            modal.Secret.from_name(hf_secret_name(), required_keys=["HF_TOKEN"])
        ],
        **DOWNLOAD_KWARGS,
    )
    def download_and_verify_checkpoint_job() -> dict[str, Any]:
        """CPU: Xet download of pinned revision + full integrity verification."""
        pins = load_huginn_pins()
        plan = build_fetch_plan(pins, hf_secret_name=hf_secret_name())
        target = artifact_dir_on_volume()
        evidence = run_checkpoint_download(
            target,
            pins=pins,
            plan=plan,
            token_env="HF_TOKEN",
            high_performance=True,
        )
        models_volume.commit()
        evidence["volume_committed"] = True
        evidence["volume_name"] = MODELS_VOLUME
        evidence["operation"] = "checkpoint_download"
        return evidence

    @app.function(
        image=gpu_image,
        volumes={
            VOLUME_MOUNT: models_volume,
            ARTIFACTS_MOUNT: artifacts_volume,
        },
        secrets=[
            modal.Secret.from_name(hf_secret_name(), required_keys=["HF_TOKEN"])
        ],
        **SMOKE_KWARGS,
    )
    def huginn_smoke_test() -> dict[str, Any]:
        """H100: native load + every T005-B smoke acceptance check (measured)."""
        pins = load_huginn_pins()
        result = execute_smoke_suite(
            artifact_dir_on_volume(),
            pins=pins,
            device="cuda",
            results_dir=Path(ARTIFACTS_MOUNT) / "t005b",
            run_id=os.environ.get("ROUTERINTERP_RUN_ID", "T005-B-gpu-smoke"),
            task_id="T005-B",
            git_commit_sha=os.environ.get("ROUTERINTERP_GIT_SHA"),
        )
        artifacts_volume.commit()
        payload = result.as_dict()
        payload["operation"] = "gpu_smoke"
        payload["volume_name"] = MODELS_VOLUME
        return payload


# Backwards-compatible aliases expected by earlier tests / docs.
download_and_verify_checkpoint = download_and_verify_checkpoint_job
huginn_smoke_test_fn = huginn_smoke_test


def resource_specs() -> dict[str, ResourceSpec]:
    return {
        "download": DOWNLOAD_SPEC,
        "smoke": SMOKE_SPEC,
        "image_build": IMAGE_BUILD_SPEC,
        "volume_create": VOLUME_CREATE_SPEC,
    }


def assert_function_kwargs_match_specs() -> None:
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
    if download_and_verify_checkpoint_job is None:
        raise RuntimeError("modal SDK is not installed")
    return run_authorized(
        "checkpoint_download",
        authorization,
        download_and_verify_checkpoint_job.remote,
        application_spec=spec or DOWNLOAD_SPEC,
        **kwargs,
    )


def submit_smoke(
    authorization: Authorization,
    spec: ResourceSpec | None = None,
    **kwargs: Any,
) -> Any:
    if huginn_smoke_test is None:
        raise RuntimeError("modal SDK is not installed")
    return run_authorized(
        "gpu_smoke",
        authorization,
        huginn_smoke_test.remote,
        application_spec=spec or SMOKE_SPEC,
        **kwargs,
    )


def submit_volume_create(
    authorization: Authorization,
    *,
    volume_name: str = MODELS_VOLUME,
) -> Any:
    """Authorize then create a Modal volume (create_if_missing only here)."""
    if modal is None:
        raise RuntimeError("modal SDK is not installed")

    def _create() -> dict[str, Any]:
        modal.Volume.from_name(volume_name, create_if_missing=True)
        return {
            "status": "created_or_exists",
            "volume_name": volume_name,
            "operation": "volume_create",
        }

    return run_authorized(
        "volume_create",
        authorization,
        _create,
        application_spec=VOLUME_CREATE_SPEC,
    )


def submit_image_build(
    authorization: Authorization,
    *,
    which: str = "gpu",
) -> Any:
    """Authorize then build the remote image (Modal Image.build)."""
    if modal is None or app is None:
        raise RuntimeError("modal SDK is not installed")
    image = gpu_image if which == "gpu" else download_image
    if image is None:
        raise RuntimeError("image definition unavailable")

    def _build() -> dict[str, Any]:
        built = image.build(app)
        return {
            "status": "built",
            "which": which,
            "operation": "image_build",
            "image_id": getattr(built, "object_id", None),
            "recipe": image_recipe(),
        }

    return run_authorized(
        "image_build",
        authorization,
        _build,
        application_spec=IMAGE_BUILD_SPEC,
    )


def integration_plan() -> dict[str, Any]:
    assert_function_kwargs_match_specs()
    return {
        "app_name": APP_NAME,
        "pinned_modal_sdk": PINNED_MODAL_SDK,
        "image_recipe": image_recipe(),
        "volume": volume_binding_plan(),
        "secret": secret_binding_plan(),
        "fetch_plan": plan_as_dict(build_fetch_plan(hf_secret_name=hf_secret_name())),
        "download_kwargs": DOWNLOAD_KWARGS,
        "smoke_kwargs": SMOKE_KWARGS,
        "cost_plan": t005b_cost_plan(),
        "xllm_commit": XLLM_COMMIT,
        "fa3_commit": FA3_COMMIT,
        "authorizations_remain_empty": True,
        "executed": False,
        "placeholder_bodies": False,
    }
