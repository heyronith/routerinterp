"""Guarded Huginn Modal jobs with isolated CPU and GPU application lifecycles.

Importing this module does not download weights, build images, create volumes,
or contact Modal. Billable actions must go through ``execute_*`` entrypoints,
which validate/consume authorization **before** ``app.run()``.

Remote jobs are **module-level functions** registered via deferred
``app.function(...)(fn)`` decoration so the pinned Modal SDK accepts them
without ``serialized=True`` / cloudpickle version skew.
"""

from __future__ import annotations

import hashlib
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
    load_image_record,
    save_image_record,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_HF_SECRET_NAME,
    DEFAULT_MODELS_VOLUME,
    build_fetch_plan,
    plan_as_dict,
)
from routerinterp.models.constraints import parse_gpu_constraints, pip_requirement_lines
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
INSTALLED_DEPS_PATH = "/opt/routerinterp-installed.txt"
CONSTRAINTS_REMOTE = "/opt/gpu_constraints.txt"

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


def approved_config_hashes() -> dict[str, str]:
    root = repo_root()
    hashes: dict[str, str] = {}
    for rel in APPROVED_CONFIG_FILES:
        payload = (root / rel).read_bytes()
        hashes[rel] = hashlib.sha256(payload).hexdigest()
    return hashes


# Build helpers required before FA3/xLLM ``--no-build-isolation`` installs.
GPU_BUILD_PYTHON_PACKAGES: tuple[str, ...] = (
    "wheel",
    "setuptools",
    "packaging",
    "ninja",
)

# Explicit host compilers for CUDA 12.8 / PyTorch Linux extensions (T005-B-R2).
GPU_CC = "/usr/bin/gcc-13"
GPU_CXX = "/usr/bin/g++-13"
GPU_CUDA_HOME = "/usr/local/cuda"

GPU_COMPILE_ENV: dict[str, str] = {
    "CC": GPU_CC,
    "CXX": GPU_CXX,
    "CUDA_HOME": GPU_CUDA_HOME,
    "TORCH_CUDA_ARCH_LIST": "9.0",
    "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
    "MAX_JOBS": "4",
    "NVCC_THREADS": "4",
    "ENABLE_FLASH_ATTENTION_3": "true",
}


def image_recipe() -> dict[str, Any]:
    pins = load_huginn_pins()
    constraints = parse_gpu_constraints()
    return {
        "python_version": "3.12",
        "cuda_base": "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04",
        "pytorch": "2.11.0+cu128",
        "pytorch_index_url": "https://download.pytorch.org/whl/cu128",
        "constraints_file": "configs/gpu_constraints.txt",
        "constraints_sha256": constraints["sha256"],
        "pinned_packages": dict(constraints["pinned"]),
        "unresolved_packages": dict(constraints["unresolved"]),
        "constraints_applied_during_image_build": True,
        "build_python_packages": {
            name: (
                "required_before_fa3_and_xllm_no_build_isolation"
                if name != "ninja"
                else "required_for_cuda_extension_builds"
            )
            for name in GPU_BUILD_PYTHON_PACKAGES
        },
        "compiler": {
            "apt_packages": ["gcc-13", "g++-13"],
            "CC": GPU_CC,
            "CXX": GPU_CXX,
            "CUDA_HOME": GPU_CUDA_HOME,
            "TORCH_CUDA_ARCH_LIST": "9.0",
            "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
            "preflight_before_expensive_compile": True,
            "source_notes": {
                "fa3": (
                    "hopper/setup.py uses FLASH_ATTENTION_FORCE_BUILD, CUDA_HOME, "
                    "and torch cpp_extension (expects g++ on Linux)"
                ),
                "xllm": (
                    "Dockerfile sets CUDA_HOME + TORCH_CUDA_ARCH_LIST=9.0; "
                    "setup.py builds CUDAExtension with CXX/NVCC flags"
                ),
            },
        },
        "installed_versions_path": INSTALLED_DEPS_PATH,
        "flash_attention": {
            "package": "flash_attn_3",
            "version": "3.0.0",
            "commit": FA3_COMMIT,
            "subdirectory": "hopper",
            "requires_build_python_packages": list(GPU_BUILD_PYTHON_PACKAGES),
            "force_build": True,
        },
        "xllm_loop": {
            "repo": "https://github.com/ifm-ai/xllm-loop",
            "commit": pins.code_commit,
            "native_loader": pins.loader,
            "requires_build_python_packages": list(GPU_BUILD_PYTHON_PACKAGES),
        },
        "huggingface_hub": PINNED_HUGGINGFACE_HUB,
        "remote_root": REMOTE_ROOT,
        "approved_config_files": list(APPROVED_CONFIG_FILES),
        "env": {
            "ENABLE_FLASH_ATTENTION_3": "true",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TORCH_CUDA_ARCH_LIST": "9.0",
            "CUDA_HOME": GPU_CUDA_HOME,
            "CC": GPU_CC,
            "CXX": GPU_CXX,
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


def image_recipe_hash() -> str:
    payload = json.dumps(image_recipe(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def attach_approved_configs(image: Any, *, copy: bool = True) -> Any:
    """Package approved configs + source — never credentials or authorizations."""
    root = repo_root()
    img = image.env({"ROUTERINTERP_ROOT": REMOTE_ROOT})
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


def build_download_image(modal_module: Any) -> Any:
    constraints = parse_gpu_constraints()
    image = (
        modal_module.Image.debian_slim(python_version="3.12")
        .add_local_file(
            str(repo_root() / "configs" / "gpu_constraints.txt"),
            CONSTRAINTS_REMOTE,
            copy=True,
        )
        .pip_install(
            f"huggingface_hub=={PINNED_HUGGINGFACE_HUB}",
            "hf_xet",
            extra_options=f"-c {CONSTRAINTS_REMOTE}",
        )
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "ROUTERINTERP_ROOT": REMOTE_ROOT,
            }
        )
    )
    img = attach_approved_configs(image, copy=True)
    # Stash classification metadata on the image env for provenance tooling.
    _ = constraints
    return img


def _gpu_compiler_preflight_command() -> str:
    """Shell + Python checks that must pass before FA3/xLLM compilation.

    Modal ``run_commands`` must receive a single shell string (one Dockerfile RUN).
    Multiline scripts are wrapped in ``bash -lc`` so newlines are not parsed as
    Dockerfile instructions (T005-B-R2 failure mode).
    """
    inner = r"""
set -euo pipefail
echo '=== T005-B compiler preflight (fail early) ==='
test -x /usr/bin/gcc-13
test -x /usr/bin/g++-13
test -x /usr/local/cuda/bin/nvcc
export PATH="/usr/local/cuda/bin:${PATH}"
export CC=/usr/bin/gcc-13
export CXX=/usr/bin/g++-13
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=9.0
export FLASH_ATTENTION_FORCE_BUILD=TRUE
echo "-- gcc-13 --"
/usr/bin/gcc-13 --version
echo "-- g++-13 --"
/usr/bin/g++-13 --version
echo "-- nvcc --"
nvcc --version
echo "-- env --"
echo "CC=$CC"
echo "CXX=$CXX"
echo "CUDA_HOME=$CUDA_HOME"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
echo "FLASH_ATTENTION_FORCE_BUILD=$FLASH_ATTENTION_FORCE_BUILD"
python - <<'PY'
import importlib
import os
import sys

import torch
from torch.utils import cpp_extension

required_env = {
    "CC": "/usr/bin/gcc-13",
    "CXX": "/usr/bin/g++-13",
    "CUDA_HOME": "/usr/local/cuda",
    "TORCH_CUDA_ARCH_LIST": "9.0",
    "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
}
for key, expected in required_env.items():
    actual = os.environ.get(key)
    print(f"env {key}={actual!r}")
    if actual != expected:
        raise SystemExit(f"incompatible env {key}: {actual!r} != {expected!r}")

print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"torch.version.cuda={torch.version.cuda}")
if not str(torch.__version__).startswith("2.11.0"):
    raise SystemExit(f"unexpected torch version {torch.__version__!r}")
if torch.version.cuda is None:
    raise SystemExit("torch was not built with CUDA")

cxx = cpp_extension.get_cxx_compiler()
print(f"torch_cpp_extension_cxx={cxx!r}")
if "g++" not in os.path.basename(cxx) and "g++" not in cxx:
    raise SystemExit(f"PyTorch cxx compiler is not g++: {cxx!r}")

for mod in ("wheel", "setuptools", "packaging", "ninja"):
    importlib.import_module(mod)
    print(f"python_dep_ok {mod}")

print("compiler_preflight_ok")
PY
""".strip()
    # Escape for embedding inside bash -lc '...'
    escaped = inner.replace("'", "'\"'\"'")
    return f"bash -lc '{escaped}'"


def build_gpu_image(modal_module: Any) -> Any:
    """CUDA / PyTorch / FA3 / xLLM image definition (not built on CPU import)."""
    pins = load_huginn_pins()
    constraints = parse_gpu_constraints()
    req_lines = [
        line
        for line in pip_requirement_lines(constraints)
        if not line.startswith("torch==")
    ]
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
            "gcc-13",
            "g++-13",
            "ninja-build",
            "cmake",
            "pkg-config",
            "ca-certificates",
        )
        .add_local_file(
            str(repo_root() / "configs" / "gpu_constraints.txt"),
            CONSTRAINTS_REMOTE,
            copy=True,
        )
        .pip_install(
            "torch==2.11.0",
            index_url="https://download.pytorch.org/whl/cu128",
            extra_options=f"-c {CONSTRAINTS_REMOTE}",
        )
        .pip_install(
            *req_lines,
            extra_options=f"-c {CONSTRAINTS_REMOTE}",
        )
        # FA3 hopper + xLLM editable installs require these under --no-build-isolation.
        .pip_install(*GPU_BUILD_PYTHON_PACKAGES)
        .run_commands(
            _gpu_compiler_preflight_command(),
            env=dict(GPU_COMPILE_ENV),
        )
        .run_commands(
            "python -m pip install --no-build-isolation "
            f'"{fa3_url}"',
            env=dict(GPU_COMPILE_ENV),
        )
        .run_commands(
            f"git clone https://github.com/ifm-ai/xllm-loop.git /opt/xllm-loop"
            f" && cd /opt/xllm-loop && git checkout {pins.code_commit}"
            " && python -m pip install -r requirements.txt"
            f" -c {CONSTRAINTS_REMOTE}"
            " && python -m pip install -e . --no-build-isolation"
            " --config-settings editable_mode=compat"
            f" && python -m pip freeze > {INSTALLED_DEPS_PATH}",
            env=dict(GPU_COMPILE_ENV),
        )
        .env(
            {
                "ENABLE_FLASH_ATTENTION_3": "true",
                "HF_XET_HIGH_PERFORMANCE": "1",
                "TORCH_CUDA_ARCH_LIST": "9.0",
                "CUDA_HOME": GPU_CUDA_HOME,
                "CC": GPU_CC,
                "CXX": GPU_CXX,
                "PYTHONPATH": "/opt/xllm-loop:${PYTHONPATH}",
                "XLLM_REPO_ROOT": "/opt/xllm-loop",
                "ROUTERINTERP_ROOT": REMOTE_ROOT,
            }
        )
    )
    return attach_approved_configs(image, copy=True)


def resolve_gpu_image(
    modal_module: Any,
    *,
    allow_rebuild: bool,
    image_id: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Resolve a GPU image.

    Smoke execution must reuse a hash-bound cached image and reattach configs.
    Unauthorized heavyweight rebuilds are refused when ``allow_rebuild`` is False.
    """
    recipe_hash = image_recipe_hash()
    config_hashes = approved_config_hashes()
    if image_id:
        img = attach_approved_configs(
            modal_module.Image.from_id(image_id), copy=True
        )
        return img, {
            "mode": "explicit_id",
            "image_id": image_id,
            "recipe_hash": recipe_hash,
            "config_hashes": config_hashes,
            "reattached_configs": True,
        }
    stored = load_image_record("gpu")
    if (
        stored
        and stored.get("recipe_hash") == recipe_hash
        and stored.get("config_hashes") == config_hashes
        and stored.get("image_id")
    ):
        img = attach_approved_configs(
            modal_module.Image.from_id(str(stored["image_id"])),
            copy=True,
        )
        return img, {
            "mode": "reuse",
            "image_id": str(stored["image_id"]),
            "recipe_hash": recipe_hash,
            "config_hashes": config_hashes,
            "reattached_configs": True,
        }
    if not allow_rebuild:
        raise PreflightError(
            "No matching authorized GPU image for the current recipe/config "
            "hashes; run the authorized image-build operation first "
            "(refusing silent heavyweight rebuild)"
        )
    img = build_gpu_image(modal_module)
    return img, {
        "mode": "definition",
        "image_id": None,
        "recipe_hash": recipe_hash,
        "config_hashes": config_hashes,
        "reattached_configs": False,
        "baked_into_definition": True,
    }


def _volume_handles(modal_module: Any) -> tuple[Any, Any]:
    models = modal_module.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    artifacts = modal_module.Volume.from_name(
        ARTIFACTS_VOLUME, create_if_missing=False
    )
    return models, artifacts


# --- Module-level remote job bodies (required by Modal 1.7 registration) ---


def download_and_verify_checkpoint_job(
    run_id: str,
    git_commit_sha: str,
    estimated_cost_usd: float,
    resource_spec_json: str,
) -> dict[str, Any]:
    """CPU download job body. Registered onto the download app at runtime."""
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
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
    modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False).commit()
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


def huginn_smoke_test(
    run_id: str,
    git_commit_sha: str,
    estimated_cost_usd: float,
    resource_spec_json: str,
) -> dict[str, Any]:
    """GPU smoke job body. Registered onto the GPU app at runtime."""
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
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
        require_fa3=True,
    )
    modal.Volume.from_name(ARTIFACTS_VOLUME, create_if_missing=False).commit()
    payload = result.as_dict()
    payload["operation"] = "gpu_smoke"
    payload["volume_name"] = MODELS_VOLUME
    freeze_path = Path(INSTALLED_DEPS_PATH)
    if freeze_path.is_file():
        payload["installed_dependencies_freeze"] = freeze_path.read_text(
            encoding="utf-8"
        )
        payload["installed_dependencies_path"] = INSTALLED_DEPS_PATH
    else:
        payload["installed_dependencies_freeze"] = None
        payload["installed_dependencies_path"] = INSTALLED_DEPS_PATH
    return payload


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
    registered = app.function(
        image=download_image,
        volumes={VOLUME_MOUNT: models_volume},
        secrets=[
            modal.Secret.from_name(hf_secret_name(), required_keys=["HF_TOKEN"])
        ],
        **DOWNLOAD_KWARGS,
    )(download_and_verify_checkpoint_job)
    _cpu_runtime = {
        "app": app,
        "image": download_image,
        "models_volume": models_volume,
        "download_and_verify_checkpoint_job": registered,
        "kind": "cpu_download",
        "function_qualname": download_and_verify_checkpoint_job.__qualname__,
    }
    return _cpu_runtime


def get_gpu_runtime(
    *,
    image_id: str | None = None,
    allow_rebuild: bool = False,
) -> dict[str, Any]:
    """Construct the GPU smoke app. Isolated from the CPU app.

    ``allow_rebuild=True`` is reserved for local definition construction and
    authorized image-build. Smoke execution must pass ``allow_rebuild=False``.
    """
    global _gpu_runtime
    if (
        _gpu_runtime is not None
        and image_id is None
        and allow_rebuild is False
        and _gpu_runtime.get("allow_rebuild") is False
    ):
        return _gpu_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    gpu_image, image_meta = resolve_gpu_image(
        modal, allow_rebuild=allow_rebuild, image_id=image_id
    )
    models_volume, artifacts_volume = _volume_handles(modal)
    app = modal.App(name=GPU_APP_NAME)
    registered = app.function(
        image=gpu_image,
        volumes={
            VOLUME_MOUNT: models_volume,
            ARTIFACTS_MOUNT: artifacts_volume,
        },
        # HF_TOKEN is intentionally omitted from the GPU inference job.
        **SMOKE_KWARGS,
    )(huginn_smoke_test)
    runtime = {
        "app": app,
        "image": gpu_image,
        "models_volume": models_volume,
        "artifacts_volume": artifacts_volume,
        "huginn_smoke_test": registered,
        "kind": "gpu_smoke",
        "image_meta": image_meta,
        "allow_rebuild": allow_rebuild,
        "function_qualname": huginn_smoke_test.__qualname__,
    }
    if image_id is None and allow_rebuild is False:
        _gpu_runtime = runtime
    elif image_id is None and allow_rebuild is True:
        # Definition-only construction may cache separately.
        _gpu_runtime = runtime
    return runtime


def reset_runtimes() -> None:
    """Test helper: drop cached CPU/GPU runtimes."""
    global _cpu_runtime, _gpu_runtime
    _cpu_runtime = None
    _gpu_runtime = None


def construct_runtimes_locally() -> dict[str, Any]:
    """Build CPU and GPU runtime definitions with the real pinned Modal SDK.

    Does not authenticate, hydrate, build remote images, create volumes, or
    invoke remotes. Used to prove function registration and image construction.
    """
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    import modal as modal_mod

    if getattr(modal_mod, "__version__", None) != PINNED_MODAL_SDK:
        raise RuntimeError(
            f"expected modal=={PINNED_MODAL_SDK}, found "
            f"{getattr(modal_mod, '__version__', None)}"
        )
    reset_runtimes()
    cpu = get_cpu_runtime()
    gpu = get_gpu_runtime(allow_rebuild=True)
    if "." in cpu["function_qualname"]:
        raise RuntimeError(
            f"download job must be module-level; got {cpu['function_qualname']}"
        )
    if "." in gpu["function_qualname"]:
        raise RuntimeError(
            f"smoke job must be module-level; got {gpu['function_qualname']}"
        )
    return {
        "modal_sdk": PINNED_MODAL_SDK,
        "cpu_app": DOWNLOAD_APP_NAME,
        "gpu_app": GPU_APP_NAME,
        "cpu_function": cpu["function_qualname"],
        "gpu_function": gpu["function_qualname"],
        "cpu_image_type": type(cpu["image"]).__name__,
        "gpu_image_type": type(gpu["image"]).__name__,
        "gpu_image_mode": gpu["image_meta"]["mode"],
        "constraints": parse_gpu_constraints(),
        "recipe_hash": image_recipe_hash(),
        "authenticated": False,
        "remote_execution": False,
    }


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
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def execute_volume_create(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
    modal_module: Any | None = None,
) -> dict[str, Any]:
    """Verify Git provenance, authorize, then create+verify both volumes."""
    git_sha = _git_sha()
    _spec, estimated = consume_authorization(
        "volume_create", authorization, requested_spec=requested_spec
    )
    result = create_volumes_verified(modal_module)
    result["estimated_cost_usd"] = estimated
    result["run_id"] = authorization.run_id
    result["git_commit_sha"] = git_sha
    return result


def execute_image_build(
    authorization: Authorization,
    *,
    which: str = "gpu",
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Verify Git provenance, authorize, then build image inside ``app.run()``."""
    git_sha = _git_sha()
    spec, estimated = consume_authorization(
        "image_build", authorization, requested_spec=requested_spec
    )
    _ = spec
    if which == "gpu":
        runtime = get_gpu_runtime(allow_rebuild=True)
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
            record = {
                "image_id": str(image_id),
                "recipe_hash": image_recipe_hash(),
                "config_hashes": approved_config_hashes(),
                "git_commit_sha": git_sha,
                "constraints_sha256": parse_gpu_constraints()["sha256"],
            }
            save_image_record(which, record)
            reset_runtimes()
            return {
                "status": "built",
                "which": which,
                "operation": "image_build",
                "image_id": str(image_id),
                "recipe": image_recipe(),
                "image_record": record,
                "estimated_cost_usd": estimated,
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "image_build_estimate_only": True,
                "installed_versions_path": INSTALLED_DEPS_PATH,
                "constraints_applied": True,
            }
        finally:
            pass


def execute_download(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Verify Git, authorize, then verify volumes and run CPU download."""
    git_sha = _git_sha()
    # Consume before any Modal hydrate / app.run / remote call.
    spec, estimated = consume_authorization(
        "checkpoint_download", authorization, requested_spec=requested_spec
    )
    runtime = get_cpu_runtime()
    runtime["models_volume"].hydrate()
    runtime["models_volume"].info()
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
    """Verify Git, authorize, then verify volumes and run H100 smoke."""
    git_sha = _git_sha()
    spec, estimated = consume_authorization(
        "gpu_smoke", authorization, requested_spec=requested_spec
    )
    # Refuse silent rebuild — require hash-bound cached image.
    runtime = get_gpu_runtime(allow_rebuild=False)
    runtime["models_volume"].hydrate()
    runtime["models_volume"].info()
    runtime["artifacts_volume"].hydrate()
    runtime["artifacts_volume"].info()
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
        "authorizations_remain_empty": False,
        "campaign_authorization_required": True,
        "executed": False,
        "placeholder_bodies": False,
        "cpu_gpu_apps_isolated": True,
        "unguarded_modal_run_forbidden": True,
        "module_level_functions": True,
        "entrypoint": "python -m routerinterp.execution.t005b_ops",
    }


# Module-import must not construct the GPU runtime.
app = None
