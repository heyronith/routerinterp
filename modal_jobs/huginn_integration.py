"""Guarded Huginn Modal jobs with isolated CPU and GPU application lifecycles.

Importing this module does not download weights, build images, create volumes,
or contact Modal. Billable actions must go through ``execute_*`` entrypoints,
which validate/consume authorization **before** ``app.run()``.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    function_kwargs_from_spec,
)
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.lifecycle import (
    OPERATION_RUN_IDS,
    consume_authorization,
    load_image_id,
    save_image_id,
)
from routerinterp.execution.provenance import local_git_state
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

PINNED_MODAL_SDK = "1.7.0"
DOWNLOAD_APP_NAME = "routerinterp-huginn-download"
GPU_APP_NAME = "routerinterp-huginn-gpu"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACTS_VOLUME = "routerinterp-artifacts"
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
ARTIFACTS_MOUNT = "/artifacts"
REMOTE_ROOT = "/opt/routerinterp"
FA3_COMMIT = "e2743ab5b3803bb672b16437ba98a3b1d4576c50"
XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"

APPROVED_CONFIG_FILES = (
    "configs/model.toml",
    "configs/compute.toml",
    "configs/xllm_dependencies.toml",
    "configs/gpu_constraints.txt",
)

DOWNLOAD_SPEC: ResourceSpec = download_resource_spec()
SMOKE_SPEC: ResourceSpec = smoke_resource_spec()
IMAGE_BUILD_SPEC: ResourceSpec = image_build_resource_spec()
VOLUME_CREATE_SPEC: ResourceSpec = volume_create_resource_spec()
DOWNLOAD_KWARGS: dict[str, Any] = function_kwargs_from_spec(DOWNLOAD_SPEC)
SMOKE_KWARGS: dict[str, Any] = function_kwargs_from_spec(SMOKE_SPEC)

# Lazily constructed runtimes — CPU path must not initialize the GPU app.
_cpu_runtime: dict[str, Any] | None = None
_gpu_runtime: dict[str, Any] | None = None

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]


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
        "constraints_file": "configs/gpu_constraints.txt",
        "flash_attention": {
            "package": "flash_attn_3",
            "version": "3.0.0",
            "commit": FA3_COMMIT,
            "subdirectory": "hopper",
        },
        "xllm_loop": {
            "repo": "https://github.com/ifm-ai/xllm-loop",
            "commit": pins.code_commit,
            "native_loader": pins.loader,
        },
        "huggingface_hub": PINNED_HUGGINGFACE_HUB,
        "remote_root": REMOTE_ROOT,
        "approved_config_files": list(APPROVED_CONFIG_FILES),
        "env": {
            "ENABLE_FLASH_ATTENTION_3": "true",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TORCH_CUDA_ARCH_LIST": "9.0",
            "ROUTERINTERP_ROOT": REMOTE_ROOT,
        },
        "build_authorized": False,
        "build_risks": [
            "FA3 hopper CUDA extension compile time/failure on Modal builders",
            "xLLM xllm_extension CUDA compile (many kernels; needs devel image)",
            "Image build wall-clock cannot be bounded reliably before execution",
            "PyTorch must install from cu128 index (PyPI default is CUDA 13.0)",
        ],
    }


def attach_approved_configs(image: Any) -> Any:
    """Package approved configs only — never credentials or authorizations."""
    root = repo_root()
    img = image.env({"ROUTERINTERP_ROOT": REMOTE_ROOT})
    for rel in APPROVED_CONFIG_FILES:
        local = root / rel
        if not local.is_file():
            raise FileNotFoundError(f"required config missing: {local}")
        img = img.add_local_file(str(local), remote_path=f"{REMOTE_ROOT}/{rel}")
    return img.add_local_python_source("routerinterp")


def build_download_image(modal_module: Any) -> Any:
    image = (
        modal_module.Image.debian_slim(python_version="3.12")
        .pip_install(
            f"huggingface_hub=={PINNED_HUGGINGFACE_HUB}",
            "hf_xet",
        )
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "ROUTERINTERP_ROOT": REMOTE_ROOT,
            }
        )
    )
    return attach_approved_configs(image)


def build_gpu_image(modal_module: Any) -> Any:
    """CUDA / PyTorch / FA3 / xLLM image definition (not built on CPU import)."""
    pins = load_huginn_pins()
    fa3_url = (
        "git+https://github.com/Dao-AILab/flash-attention.git@"
        f"{FA3_COMMIT}#subdirectory=hopper"
    )
    image = (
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
            " --config-settings editable_mode=compat"
            " && python -m pip freeze > /opt/routerinterp-installed.txt",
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
                "ROUTERINTERP_ROOT": REMOTE_ROOT,
            }
        )
    )
    return attach_approved_configs(image)


def _volume_handles(modal_module: Any) -> tuple[Any, Any]:
    models = modal_module.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    artifacts = modal_module.Volume.from_name(
        ARTIFACTS_VOLUME, create_if_missing=False
    )
    return models, artifacts


def get_cpu_runtime() -> dict[str, Any]:
    """Construct the CPU download app only (never initializes GPU image/app)."""
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    download_image = build_download_image(modal)
    models_volume, _artifacts = _volume_handles(modal)
    app = modal.App(name=DOWNLOAD_APP_NAME)

    @app.function(
        image=download_image,
        volumes={VOLUME_MOUNT: models_volume},
        secrets=[
            modal.Secret.from_name(hf_secret_name(), required_keys=["HF_TOKEN"])
        ],
        **DOWNLOAD_KWARGS,
    )
    def download_and_verify_checkpoint_job(
        run_id: str,
        git_commit_sha: str,
        estimated_cost_usd: float,
        resource_spec_json: str,
    ) -> dict[str, Any]:
        os.environ["ROUTERINTERP_ROOT"] = REMOTE_ROOT
        os.environ["ROUTERINTERP_RUN_ID"] = run_id
        os.environ["ROUTERINTERP_GIT_SHA"] = git_commit_sha
        pins = load_huginn_pins()
        plan = build_fetch_plan(pins, hf_secret_name=hf_secret_name())
        evidence = run_checkpoint_download(
            artifact_dir_on_volume(),
            pins=pins,
            plan=plan,
            token_env="HF_TOKEN",
            high_performance=True,
        )
        models_volume.commit()
        evidence.update(
            {
                "volume_committed": True,
                "volume_name": MODELS_VOLUME,
                "operation": "checkpoint_download",
                "run_id": run_id,
                "git_commit_sha": git_commit_sha,
                "estimated_cost_usd": estimated_cost_usd,
                "resource_spec": json.loads(resource_spec_json),
                "routerinterp_root": os.environ.get("ROUTERINTERP_ROOT"),
            }
        )
        return evidence

    _cpu_runtime = {
        "app": app,
        "image": download_image,
        "models_volume": models_volume,
        "download_and_verify_checkpoint_job": download_and_verify_checkpoint_job,
        "kind": "cpu_download",
    }
    return _cpu_runtime


def get_gpu_runtime(*, image_id: str | None = None) -> dict[str, Any]:
    """Construct the GPU smoke app (heavyweight image). Isolated from CPU app."""
    global _gpu_runtime
    if _gpu_runtime is not None and image_id is None:
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    if image_id:
        gpu_image = modal.Image.from_id(image_id)
    else:
        stored = load_image_id("gpu")
        gpu_image = (
            modal.Image.from_id(stored) if stored else build_gpu_image(modal)
        )
    models_volume, artifacts_volume = _volume_handles(modal)
    app = modal.App(name=GPU_APP_NAME)

    @app.function(
        image=gpu_image,
        volumes={
            VOLUME_MOUNT: models_volume,
            ARTIFACTS_MOUNT: artifacts_volume,
        },
        # HF_TOKEN is intentionally omitted from the GPU inference job.
        **SMOKE_KWARGS,
    )
    def huginn_smoke_test(
        run_id: str,
        git_commit_sha: str,
        estimated_cost_usd: float,
        resource_spec_json: str,
    ) -> dict[str, Any]:
        os.environ["ROUTERINTERP_ROOT"] = REMOTE_ROOT
        os.environ["ROUTERINTERP_RUN_ID"] = run_id
        os.environ["ROUTERINTERP_GIT_SHA"] = git_commit_sha
        os.environ["ENABLE_FLASH_ATTENTION_3"] = "true"
        pins = load_huginn_pins()
        result = execute_smoke_suite(
            artifact_dir_on_volume(),
            pins=pins,
            device="cuda",
            results_dir=Path(ARTIFACTS_MOUNT) / "t005b",
            run_id=run_id,
            task_id="T005-B",
            git_commit_sha=git_commit_sha,
            estimated_cost_usd=estimated_cost_usd,
            resource_spec=json.loads(resource_spec_json),
        )
        artifacts_volume.commit()
        payload = result.as_dict()
        payload["operation"] = "gpu_smoke"
        payload["volume_name"] = MODELS_VOLUME
        return payload

    runtime = {
        "app": app,
        "image": gpu_image,
        "models_volume": models_volume,
        "artifacts_volume": artifacts_volume,
        "huginn_smoke_test": huginn_smoke_test,
        "kind": "gpu_smoke",
        "image_id": image_id or load_image_id("gpu"),
    }
    if image_id is None:
        _gpu_runtime = runtime
    return runtime


def reset_runtimes() -> None:
    """Test helper: drop cached CPU/GPU runtimes."""
    global _cpu_runtime, _gpu_runtime
    _cpu_runtime = None
    _gpu_runtime = None


def volume_binding_plan() -> dict[str, Any]:
    return {
        "models": MODELS_VOLUME,
        "artifacts": ARTIFACTS_VOLUME,
        "mounts": {VOLUME_MOUNT: MODELS_VOLUME, ARTIFACTS_MOUNT: ARTIFACTS_VOLUME},
        "create_api": "modal.Volume.objects.create",
        "verify_api": "Volume.hydrate + Volume.info",
        "create_if_missing_default": False,
    }


def secret_binding_plan() -> dict[str, Any]:
    return {
        "modal_secret_name": hf_secret_name(),
        "env_var": "HF_TOKEN",
        "download_only": True,
        "gpu_job_receives_hf_token": False,
        "never_log_or_print_token": True,
        "required_keys": ["HF_TOKEN"],
    }


def create_volumes_verified(
    modal_module: Any | None = None,
    *,
    names: tuple[str, ...] = (MODELS_VOLUME, ARTIFACTS_VOLUME),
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


def _git_sha() -> str:
    sha, _tree = local_git_state()
    env = os.environ.get("ROUTERINTERP_GIT_SHA")
    if env and len(env) == 40:
        return env
    if sha and sha != "pending" and len(sha) == 40:
        return sha
    raise PreflightError("git commit SHA unavailable for provenance binding")


def execute_volume_create(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    modal_module: Any | None = None,
) -> dict[str, Any]:
    """Authorize, then create+verify both required volumes."""
    _spec, estimated = consume_authorization(
        "volume_create", authorization, requested_spec=requested_spec
    )
    result = create_volumes_verified(modal_module)
    result["estimated_cost_usd"] = estimated
    result["run_id"] = authorization.run_id
    return result


def execute_image_build(
    authorization: Authorization,
    *,
    which: str = "gpu",
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Authorize, then build the selected image inside ``app.run()``."""
    spec, estimated = consume_authorization(
        "image_build", authorization, requested_spec=requested_spec
    )
    _ = spec
    if which == "gpu":
        runtime = get_gpu_runtime()
    elif which == "download":
        runtime = get_cpu_runtime()
    else:
        raise PreflightError(f"unknown image target: {which}")
    app = runtime["app"]
    image = runtime["image"]
    with app.run():
        try:
            built = image.build(app)
            image_id = getattr(built, "object_id", None) or getattr(
                built, "image_id", None
            )
            if not image_id:
                raise RuntimeError("Modal image build did not return an image ID")
            save_image_id(which, str(image_id))
            reset_runtimes()
            return {
                "status": "built",
                "which": which,
                "operation": "image_build",
                "image_id": str(image_id),
                "recipe": image_recipe(),
                "estimated_cost_usd": estimated,
                "run_id": authorization.run_id,
                "image_build_estimate_only": True,
                "installed_versions_path": "/opt/routerinterp-installed.txt",
            }
        finally:
            pass


def execute_download(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Authorize first, then verify volumes and run CPU download in app.run()."""
    # Consume before any Modal hydrate / app.run / remote call.
    spec, estimated = consume_authorization(
        "checkpoint_download", authorization, requested_spec=requested_spec
    )
    runtime = get_cpu_runtime()
    runtime["models_volume"].hydrate()
    runtime["models_volume"].info()
    git_sha = _git_sha()
    with runtime["app"].run():
        try:
            return runtime["download_and_verify_checkpoint_job"].remote(
                run_id=authorization.run_id,
                git_commit_sha=git_sha,
                estimated_cost_usd=estimated,
                resource_spec_json=json.dumps(spec.__dict__, sort_keys=True),
            )
        finally:
            pass


def execute_smoke(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Authorize first, then verify volumes and run H100 smoke in app.run()."""
    spec, estimated = consume_authorization(
        "gpu_smoke", authorization, requested_spec=requested_spec
    )
    runtime = get_gpu_runtime()
    runtime["models_volume"].hydrate()
    runtime["models_volume"].info()
    runtime["artifacts_volume"].hydrate()
    runtime["artifacts_volume"].info()
    git_sha = _git_sha()
    with runtime["app"].run():
        try:
            return runtime["huginn_smoke_test"].remote(
                run_id=authorization.run_id,
                git_commit_sha=git_sha,
                estimated_cost_usd=estimated,
                resource_spec_json=json.dumps(spec.__dict__, sort_keys=True),
            )
        finally:
            pass


# Backwards-compatible thin wrappers used by older tests.
def submit_download(
    authorization: Authorization,
    spec: ResourceSpec | None = None,
    **_kwargs: Any,
) -> Any:
    return execute_download(authorization, requested_spec=spec)


def submit_smoke(
    authorization: Authorization,
    spec: ResourceSpec | None = None,
    **_kwargs: Any,
) -> Any:
    return execute_smoke(authorization, requested_spec=spec)


def submit_volume_create(
    authorization: Authorization,
    *,
    volume_name: str = MODELS_VOLUME,
) -> Any:
    _ = volume_name  # both required volumes are created together
    return execute_volume_create(authorization)


def submit_image_build(
    authorization: Authorization,
    *,
    which: str = "gpu",
) -> Any:
    return execute_image_build(authorization, which=which)


def integration_plan() -> dict[str, Any]:
    assert_function_kwargs_match_specs()
    return {
        "download_app_name": DOWNLOAD_APP_NAME,
        "gpu_app_name": GPU_APP_NAME,
        "pinned_modal_sdk": PINNED_MODAL_SDK,
        "image_recipe": image_recipe(),
        "volume": volume_binding_plan(),
        "secret": secret_binding_plan(),
        "fetch_plan": plan_as_dict(build_fetch_plan(hf_secret_name=hf_secret_name())),
        "download_kwargs": DOWNLOAD_KWARGS,
        "smoke_kwargs": SMOKE_KWARGS,
        "cost_plan": t005b_cost_plan(),
        "operation_run_ids": dict(OPERATION_RUN_IDS),
        "xllm_commit": XLLM_COMMIT,
        "fa3_commit": FA3_COMMIT,
        "authorizations_remain_empty": True,
        "executed": False,
        "placeholder_bodies": False,
        "cpu_gpu_apps_isolated": True,
        "unguarded_modal_run_forbidden": True,
    }


# Module-import must not construct the GPU runtime.
download_and_verify_checkpoint_job = None
huginn_smoke_test = None
download_and_verify_checkpoint = None
app = None
