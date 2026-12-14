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
import subprocess
import sys
from pathlib import Path
from typing import Any

from modal_jobs.compile_stages import compile_fa3_bounded, compile_xllm_bounded
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    function_kwargs_from_spec,
)
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.campaign_guards import (
    PROPOSED_REVISED_CAMPAIGN_CAP_USD,
)
from routerinterp.execution.lifecycle import (
    OPERATION_RUN_IDS,
    consume_authorization,
    load_image_record,
    save_image_record,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.models.bounded_compile import (
    AGGREGATE_WATCHDOG_SECONDS,
    FA3_ENVELOPE,
    FLASH_ATTENTION_DISABLE_BACKWARD_INVESTIGATION,
    FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED,
    FLASH_ATTENTION_DISABLE_SM80,
    XLLM_ENVELOPE,
    fa3_compile_env,
    recovery_cost_plan,
    xllm_compile_env,
)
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
GPU_SCRIPTS_DIR = "modal_jobs/scripts"
GPU_PREFLIGHT_SCRIPT = f"{GPU_SCRIPTS_DIR}/gpu_compiler_preflight.sh"
GPU_POST_VALIDATE_SCRIPT = f"{GPU_SCRIPTS_DIR}/gpu_post_install_validate.sh"
GPU_VALIDATE_LIB = f"{GPU_SCRIPTS_DIR}/gpu_image_validate.py"
GPU_PREFLIGHT_REMOTE = f"{REMOTE_ROOT}/scripts/gpu_compiler_preflight.sh"
GPU_POST_VALIDATE_REMOTE = f"{REMOTE_ROOT}/scripts/gpu_post_install_validate.sh"
GPU_VALIDATE_LIB_REMOTE = f"{REMOTE_ROOT}/scripts/gpu_image_validate.py"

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

GPU_HOST_COMPILER_ENV: dict[str, str] = {
    "CC": GPU_CC,
    "CXX": GPU_CXX,
    "CUDA_HOME": GPU_CUDA_HOME,
    "ENABLE_FLASH_ATTENTION_3": "true",
    "ROUTERINTERP_INSTALLED_DEPS_PATH": INSTALLED_DEPS_PATH,
}

# Shared host-compiler env for preflight / post-validate RUN layers.
GPU_COMPILE_ENV: dict[str, str] = {
    **GPU_HOST_COMPILER_ENV,
    "TORCH_CUDA_ARCH_LIST": "9.0",
    "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
    "FLASH_ATTENTION_DISABLE_SM80": FLASH_ATTENTION_DISABLE_SM80,
    "MAX_JOBS": str(FA3_ENVELOPE.max_jobs),
    "NVCC_THREADS": str(FA3_ENVELOPE.nvcc_threads),
}


def fa3_stage_env() -> dict[str, str]:
    """FA3 ``run_function`` env: host compilers + bounded envelope + DISABLE_SM80."""
    env = {**GPU_HOST_COMPILER_ENV, **fa3_compile_env()}
    env["FLASH_ATTENTION_DISABLE_SM80"] = FLASH_ATTENTION_DISABLE_SM80
    return env


def xllm_stage_env() -> dict[str, str]:
    """xLLM ``run_function`` env: host compilers + independent bounded envelope."""
    return {**GPU_HOST_COMPILER_ENV, **xllm_compile_env()}


def _script_identity(rel_path: str) -> dict[str, str]:
    path = repo_root() / rel_path
    text = path.read_text(encoding="utf-8")
    return {
        "path": rel_path,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "content": text,
    }


def image_recipe() -> dict[str, Any]:
    pins = load_huginn_pins()
    constraints = parse_gpu_constraints()
    preflight = _script_identity(GPU_PREFLIGHT_SCRIPT)
    post_validate = _script_identity(GPU_POST_VALIDATE_SCRIPT)
    validate_lib = _script_identity(GPU_VALIDATE_LIB)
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
            "preflight_script": preflight,
            "post_validate_script": post_validate,
            "validate_lib": validate_lib,
            "preflight_before_expensive_compile": True,
            "nvcc_release_parse": "regex:release\\s+(MAJOR.MINOR)",
            "abi_check": (
                "torch.utils.cpp_extension."
                "get_compiler_abi_compatibility_and_version"
            ),
            "post_install_version_source": "importlib.metadata",
            "source_notes": {
                "fa3": (
                    "hopper/setup.py uses FLASH_ATTENTION_FORCE_BUILD, CUDA_HOME, "
                    "and torch cpp_extension (expects g++ on Linux); pinned "
                    f"commit {FA3_COMMIT}"
                ),
                "xllm": (
                    "Dockerfile sets CUDA_HOME + TORCH_CUDA_ARCH_LIST=9.0; "
                    "setup.py builds CUDAExtension with CXX/NVCC flags; pinned "
                    f"commit {XLLM_COMMIT}"
                ),
            },
        },
        "build_stages": [
            "base_cuda_pytorch",
            "compiler_preflight",
            "fa3_compile",
            "xllm_compile",
            "post_install_validate",
        ],
        "bounded_compile": {
            "modal_api": "Image.run_function",
            "modal_sdk": PINNED_MODAL_SDK,
            "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
            "flash_attention_disable_sm80": FLASH_ATTENTION_DISABLE_SM80,
            "flash_attention_disable_backward_proposed": (
                FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED
            ),
            "flash_attention_disable_backward_investigation": (
                FLASH_ATTENTION_DISABLE_BACKWARD_INVESTIGATION
            ),
            "fa3": FA3_ENVELOPE.to_dict(),
            "xllm": XLLM_ENVELOPE.to_dict(),
            "wheel_artifacts_volume": ARTIFACTS_VOLUME,
            "wheel_artifacts_mount": ARTIFACTS_MOUNT,
            "recovery_cost_plan_usd": recovery_cost_plan().total_usd,
            "recovery_authorization_usd": recovery_cost_plan().authorization_usd,
            "proposed_revised_campaign_cap_usd": (
                PROPOSED_REVISED_CAMPAIGN_CAP_USD
            ),
        },
        "installed_versions_path": INSTALLED_DEPS_PATH,
        "flash_attention": {
            "package": "flash_attn_3",
            "version": "3.0.0",
            "commit": FA3_COMMIT,
            "subdirectory": "hopper",
            "requires_build_python_packages": list(GPU_BUILD_PYTHON_PACKAGES),
            "force_build": True,
            "disable_sm80": True,
            "disable_backward_proposed": FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED,
            "bounded_stage": FA3_ENVELOPE.to_dict(),
            "install": (
                "python -m pip install --no-build-isolation "
                f"git+https://github.com/Dao-AILab/flash-attention.git@"
                f"{FA3_COMMIT}#subdirectory=hopper"
            ),
        },
        "xllm_loop": {
            "repo": "https://github.com/ifm-ai/xllm-loop",
            "commit": pins.code_commit,
            "native_loader": pins.loader,
            "requires_build_python_packages": list(GPU_BUILD_PYTHON_PACKAGES),
            "install_steps": [
                "git clone https://github.com/ifm-ai/xllm-loop.git /opt/xllm-loop",
                f"git checkout {pins.code_commit}",
                f"python -m pip install -r requirements.txt -c {CONSTRAINTS_REMOTE}",
                (
                    "python -m pip install -e . --no-build-isolation "
                    "--config-settings editable_mode=compat"
                ),
            ],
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
            (
                "Compile stages use Image.run_function bounds; "
                "aggregate watchdog covers startup"
            ),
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


def _fa3_install_command() -> str:
    """Single-line FA3 hopper install (pinned commit; no multiline shell)."""
    return (
        "python -m pip install --no-build-isolation "
        '"git+https://github.com/Dao-AILab/flash-attention.git@'
        f'{FA3_COMMIT}#subdirectory=hopper"'
    )


def _xllm_install_command(*, code_commit: str) -> str:
    """Single-line xLLM clone + pinned checkout + editable CUDA build."""
    if code_commit != XLLM_COMMIT:
        raise ValueError(
            f"xLLM commit mismatch: pins={code_commit!r} constant={XLLM_COMMIT!r}"
        )
    return (
        "git clone https://github.com/ifm-ai/xllm-loop.git /opt/xllm-loop"
        f" && cd /opt/xllm-loop && git checkout {code_commit}"
        " && python -m pip install -r requirements.txt"
        f" -c {CONSTRAINTS_REMOTE}"
        " && python -m pip install -e . --no-build-isolation"
        " --config-settings editable_mode=compat"
    )


def _post_install_validate_command() -> str:
    """Single-line freeze + dependency validation after FA3/xLLM."""
    return (
        f"python -m pip freeze > {INSTALLED_DEPS_PATH}"
        f" && bash {GPU_POST_VALIDATE_REMOTE}"
    )


def gpu_image_shell_run_commands() -> list[dict[str, str]]:
    """Shell stages that remain Modal ``run_commands`` / Dockerfile ``RUN`` layers."""
    return [
        {
            "stage": "compiler_preflight",
            "command": f"bash {GPU_PREFLIGHT_REMOTE}",
        },
        {
            "stage": "post_install_validate",
            "command": _post_install_validate_command(),
        },
    ]


def gpu_image_build_commands() -> list[dict[str, Any]]:
    """Documented compile/install commands (syntax-checked; FA3/xLLM via run_function).

    Preflight and post-validate still become ``RUN`` layers. FA3/xLLM command
    strings remain single-line (no embedded newlines) for bash -n validation and
    provenance documentation; they execute inside bounded ``run_function`` bodies
    rather than unbounded ``run_commands`` layers.
    """
    pins = load_huginn_pins()
    return [
        {
            "stage": "compiler_preflight",
            "command": f"bash {GPU_PREFLIGHT_REMOTE}",
        },
        {
            "stage": "fa3_compile",
            "command": _fa3_install_command(),
            "execution": "Image.run_function",
        },
        {
            "stage": "xllm_compile",
            "command": _xllm_install_command(code_commit=pins.code_commit),
            "execution": "Image.run_function",
        },
        {
            "stage": "post_install_validate",
            "command": _post_install_validate_command(),
        },
    ]


def validate_gpu_build_command_syntax() -> dict[str, Any]:
    """Local ``bash -n`` checks for build scripts and generated RUN commands.

    Does not contact Modal and does not compile FA3/xLLM.
    """
    root = repo_root()
    script_checks: list[dict[str, Any]] = []
    for rel in (GPU_PREFLIGHT_SCRIPT, GPU_POST_VALIDATE_SCRIPT):
        path = root / rel
        proc = subprocess.run(
            ["bash", "-n", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        script_checks.append(
            {
                "path": rel,
                "ok": proc.returncode == 0,
                "stderr": proc.stderr.strip(),
            }
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"bash -n failed for {rel}: {proc.stderr.strip() or proc.stdout}"
            )
    py_path = root / GPU_VALIDATE_LIB
    py_proc = subprocess.run(
        [sys.executable, "-m", "py_compile", str(py_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    script_checks.append(
        {
            "path": GPU_VALIDATE_LIB,
            "ok": py_proc.returncode == 0,
            "stderr": py_proc.stderr.strip(),
        }
    )
    if py_proc.returncode != 0:
        raise RuntimeError(
            f"py_compile failed for {GPU_VALIDATE_LIB}: "
            f"{py_proc.stderr.strip() or py_proc.stdout}"
        )

    command_checks: list[dict[str, Any]] = []
    for entry in gpu_image_build_commands():
        cmd = entry["command"]
        if "\n" in cmd or "\r" in cmd:
            raise RuntimeError(
                f"stage {entry['stage']!r} command embeds newlines "
                "(invalid for Modal run_commands Dockerfile RUN)"
            )
        proc = subprocess.run(
            ["bash", "-n", "-c", cmd],
            check=False,
            capture_output=True,
            text=True,
        )
        command_checks.append(
            {
                "stage": entry["stage"],
                "command": cmd,
                "ok": proc.returncode == 0,
                "stderr": proc.stderr.strip(),
            }
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"bash -n -c failed for stage {entry['stage']!r}: "
                f"{proc.stderr.strip() or proc.stdout}"
            )

    return {
        "ok": True,
        "remote_build_executed": False,
        "script_checks": script_checks,
        "command_checks": command_checks,
    }


def _unwrap_modal_image(image: Any) -> Any:
    """Return the underlying ``modal._image._Image`` for a blocking Image."""
    for attr in dir(image):
        if attr.startswith("_sync_original_"):
            return getattr(image, attr)
    return image


def _collect_dockerfile_run_commands(image: Any) -> list[str]:
    """Walk Modal Image layers and collect ``RUN`` bodies (local, no hydrate)."""
    from modal._image import DockerfileSpec  # pinned SDK internal

    version = "2025.06"
    seen: set[int] = set()
    runs: list[str] = []

    def walk(node: Any) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        load = getattr(node, "_load", None)
        if load is not None and getattr(load, "__closure__", None):
            for cell in load.__closure__:
                contents = cell.cell_contents
                if not callable(contents):
                    continue
                try:
                    spec = contents(version)
                except (TypeError, ValueError, AttributeError, KeyError):
                    continue
                if isinstance(spec, DockerfileSpec):
                    for command in spec.commands:
                        if command.startswith("RUN "):
                            runs.append(command[4:])
                    break
        deps_fn = getattr(node, "_deps", None)
        if deps_fn is None:
            return
        for dep in deps_fn():
            if type(dep).__name__ == "_Image":
                walk(dep)

    walk(_unwrap_modal_image(image))
    return runs


def validate_gpu_image_definition_local(modal_module: Any) -> dict[str, Any]:
    """Construct the GPU Image with the pinned Modal SDK and inspect layers.

    This validates image **definition** only. It does **not** call
    ``Image.build`` / ``hydrate`` and does **not** compile FA3 or xLLM remotely.
    """
    sdk_version = getattr(modal_module, "__version__", None)
    if sdk_version != PINNED_MODAL_SDK:
        raise RuntimeError(
            f"Modal SDK {sdk_version!r} != pinned {PINNED_MODAL_SDK!r}"
        )
    syntax = validate_gpu_build_command_syntax()
    image = build_gpu_image(modal_module)
    run_commands = _collect_dockerfile_run_commands(image)
    expected_shell = {entry["command"] for entry in gpu_image_shell_run_commands()}
    missing = sorted(expected_shell - set(run_commands))
    multiline = [cmd for cmd in run_commands if "\n" in cmd or "\r" in cmd]
    if missing:
        raise RuntimeError(f"expected RUN commands missing from Image: {missing}")
    if multiline:
        raise RuntimeError(
            f"Image definition still embeds multiline RUN commands: {multiline!r}"
        )
    # Shell stage markers must appear as independent single-line RUN layers.
    for needle in (
        f"bash {GPU_PREFLIGHT_REMOTE}",
        f"bash {GPU_POST_VALIDATE_REMOTE}",
    ):
        if not any(needle in cmd for cmd in run_commands):
            raise RuntimeError(f"Image RUN layers missing expected marker {needle!r}")
    # FA3/xLLM must not remain unbounded run_commands layers.
    for commit in (FA3_COMMIT, XLLM_COMMIT):
        if any(commit in cmd for cmd in run_commands):
            raise RuntimeError(
                f"compile commit {commit!r} still present in unbounded RUN layers"
            )

    build_source = inspect.getsource(build_gpu_image)
    run_function_count = build_source.count(".run_function(")
    run_commands_count = build_source.count(".run_commands(")
    if run_function_count != 2:
        raise RuntimeError(
            "expected exactly 2 bounded run_function stages, "
            f"found {run_function_count}"
        )
    if run_commands_count != 2:
        raise RuntimeError(
            "expected exactly 2 shell run_commands stages, "
            f"found {run_commands_count}"
        )
    if "FLASH_ATTENTION_DISABLE_SM80" not in build_source:
        raise RuntimeError(
            "build_gpu_image missing FLASH_ATTENTION_DISABLE_SM80 wiring"
        )
    if (
        "compile_fa3_bounded" not in build_source
        or "compile_xllm_bounded" not in build_source
    ):
        raise RuntimeError(
            "build_gpu_image missing bounded compile stage callables"
        )

    recipe = image_recipe()
    bounded = recipe.get("bounded_compile") or {}
    if bounded.get("flash_attention_disable_sm80") != FLASH_ATTENTION_DISABLE_SM80:
        raise RuntimeError("recipe missing FLASH_ATTENTION_DISABLE_SM80=TRUE")
    fa3_timeout = int(bounded.get("fa3", {}).get("timeout_seconds", 0))
    if fa3_timeout != FA3_ENVELOPE.timeout_seconds:
        raise RuntimeError("recipe FA3 timeout does not match envelope")
    if float(bounded.get("fa3", {}).get("cpu", 0)) != FA3_ENVELOPE.cpu:
        raise RuntimeError("recipe FA3 cpu does not match envelope")

    return {
        "ok": True,
        "sdk_version": sdk_version,
        "pinned_sdk": PINNED_MODAL_SDK,
        "local_definition_validated": True,
        "remote_build_executed": False,
        "fa3_compiled": False,
        "xllm_compiled": False,
        "syntax": syntax,
        "run_command_count": len(run_commands),
        "run_function_stages": 2,
        "shell_run_stages": 2,
        "stage_commands": gpu_image_build_commands(),
        "shell_run_commands": gpu_image_shell_run_commands(),
        "multiline_run_commands": multiline,
        "recipe_hash": image_recipe_hash(),
        "bounded_compile": bounded,
        "disable_backward_proposed": FLASH_ATTENTION_DISABLE_BACKWARD_PROPOSED,
    }


def build_gpu_image(modal_module: Any) -> Any:
    """CUDA / PyTorch / FA3 / xLLM image definition (not built on CPU import).

    Compiler preflight and post-validation remain single-line ``run_commands``
    layers. FA3 and xLLM compile stages use separately bounded
    ``Image.run_function`` envelopes (Modal SDK 1.7.0) with artifact-volume
    wheel persistence. Definition construction does not hydrate or compile.
    """
    constraints = parse_gpu_constraints()
    req_lines = [
        line
        for line in pip_requirement_lines(constraints)
        if not line.startswith("torch==")
    ]
    root = repo_root()
    compile_env = dict(GPU_COMPILE_ENV)
    stages = {entry["stage"]: entry["command"] for entry in gpu_image_build_commands()}
    artifacts_vol = modal_module.Volume.from_name(
        ARTIFACTS_VOLUME, create_if_missing=False
    )
    fa3_env = fa3_stage_env()
    xllm_env = xllm_stage_env()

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
            str(root / "configs" / "gpu_constraints.txt"),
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
        .add_local_file(
            str(root / GPU_VALIDATE_LIB),
            GPU_VALIDATE_LIB_REMOTE,
            copy=True,
        )
        .add_local_file(
            str(root / GPU_PREFLIGHT_SCRIPT),
            GPU_PREFLIGHT_REMOTE,
            copy=True,
        )
        .add_local_file(
            str(root / GPU_POST_VALIDATE_SCRIPT),
            GPU_POST_VALIDATE_REMOTE,
            copy=True,
        )
        # Stage: compiler_preflight (fail before expensive FA3/xLLM compile).
        .run_commands(
            stages["compiler_preflight"],
            env=compile_env,
        )
        # Stage: fa3_compile — separately bounded Image.run_function.
        .run_function(
            compile_fa3_bounded,
            volumes={ARTIFACTS_MOUNT: artifacts_vol},
            timeout=FA3_ENVELOPE.timeout_seconds,
            cpu=FA3_ENVELOPE.cpu,
            memory=FA3_ENVELOPE.memory_mib,
            env=fa3_env,
        )
        # Stage: xllm_compile — independently bounded Image.run_function.
        .run_function(
            compile_xllm_bounded,
            volumes={ARTIFACTS_MOUNT: artifacts_vol},
            timeout=XLLM_ENVELOPE.timeout_seconds,
            cpu=XLLM_ENVELOPE.cpu,
            memory=XLLM_ENVELOPE.memory_mib,
            env=xllm_env,
        )
        # Stage: post_install_validate (freeze + importability checks).
        .run_commands(
            stages["post_install_validate"],
            env=compile_env,
        )
        .env(
            {
                "ENABLE_FLASH_ATTENTION_3": "true",
                "HF_XET_HIGH_PERFORMANCE": "1",
                "TORCH_CUDA_ARCH_LIST": "9.0",
                "FLASH_ATTENTION_DISABLE_SM80": FLASH_ATTENTION_DISABLE_SM80,
                "CUDA_HOME": GPU_CUDA_HOME,
                "CC": GPU_CC,
                "CXX": GPU_CXX,
                "PYTHONPATH": "/opt/xllm-loop:${PYTHONPATH}",
                "XLLM_REPO_ROOT": "/opt/xllm-loop",
                "ROUTERINTERP_ROOT": REMOTE_ROOT,
                "ROUTERINTERP_INSTALLED_DEPS_PATH": INSTALLED_DEPS_PATH,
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


def _image_build_stop_fn(
    app: Any | None, *, app_id: str | None = None
) -> dict[str, Any]:
    """Remote Modal cancellation with app-id capture and termination verification.

    Uses Modal 1.7.0 ``App.stop`` / ``App.info`` / ``App.lookup``. When the
    aggregate timeout fires before ``app_id`` capture, returns a fail-closed
    pre-app_id result (never claims success). When ``app_id`` is known but the
    live handle is missing, looks up that exact App by ID.
    """
    from routerinterp.execution.modal_cancel import (
        is_modal_app_id,
        pre_app_id_timeout_result,
        stop_and_verify_app,
        stop_and_verify_by_app_id,
    )

    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(
            detail="image_build stop_fn before app_id capture"
        )
    assert app_id is not None
    if app is None:
        return stop_and_verify_by_app_id(str(app_id))
    return stop_and_verify_app(app, app_id=str(app_id))


def execute_image_build(
    authorization: Authorization,
    *,
    which: str = "gpu",
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Verify Git provenance, authorize, then build image inside ``app.run()``.

    Aggregate watchdog monitoring starts before any potentially blocking Modal
    lifecycle operation (including ``app.run()``). Recovery cost is bound to the
    authorization/ledger boundary before remote contact. Remote builds are not
    executed under the T005-B-R4-A-R1 $0 authorization.
    """
    from routerinterp.execution.watchdog import AggregateWatchdog
    from routerinterp.models.bounded_compile import (
        AGREED_RECOVERY_AUTHORIZATION_USD,
        recovery_cost_plan,
    )

    git_sha = _git_sha()
    app_holder: dict[str, Any] = {"app": None, "app_id": None}
    watchdog = AggregateWatchdog(
        limit_seconds=float(AGGREGATE_WATCHDOG_SECONDS),
        stop_fn=lambda: _image_build_stop_fn(
            app_holder["app"], app_id=app_holder.get("app_id")
        ),
    )
    # Start monitoring before authorization I/O completes and before app.run().
    watchdog.start()
    poller = watchdog.start_background_poller(interval_seconds=5.0)
    try:
        watchdog.mark_stage("watchdog_armed_pre_remote")
        # Recovery plan bound to ledger consumption (rejects under $15 campaign).
        plan = recovery_cost_plan()
        if abs(plan.authorization_usd - AGREED_RECOVERY_AUTHORIZATION_USD) > 1e-9:
            raise PreflightError("recovery authorization amount drift")
        watchdog.mark_stage("recovery_cost_bound")
        watchdog.raise_if_failed()
        spec, estimated = consume_authorization(
            "image_build", authorization, requested_spec=requested_spec
        )
        _ = spec
        if estimated + 1e-9 < AGREED_RECOVERY_AUTHORIZATION_USD:
            raise PreflightError(
                "image_build ledger amount below agreed recovery authorization"
            )
        watchdog.mark_stage("authorization_consumed", detail=str(estimated))
        watchdog.raise_if_failed()
        if which == "gpu":
            runtime = get_gpu_runtime(allow_rebuild=True)
        elif which == "download":
            runtime = get_cpu_runtime()
        else:
            raise PreflightError(f"unknown image target: {which}")
        app = runtime["app"]
        image = runtime["image"]
        app_holder["app"] = app
        watchdog.mark_stage("pre_app_run")
        watchdog.raise_if_failed()
        with app.run():
            captured_id = getattr(app, "app_id", None)
            if captured_id:
                app_holder["app_id"] = str(captured_id)
            watchdog.mark_stage(
                "app_started", detail=str(app_holder.get("app_id"))
            )
            watchdog.raise_if_failed()
            watchdog.mark_stage("image_build_start")
            built = image.build(app)
            watchdog.raise_if_failed()
            watchdog.mark_stage("image_build_complete")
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
                "app_id": app_holder.get("app_id"),
                "recovery_authorization_usd": estimated,
            }
            save_image_record(which, record)
            reset_runtimes()
            return {
                "status": "built",
                "which": which,
                "operation": "image_build",
                "image_id": str(image_id),
                "app_id": app_holder.get("app_id"),
                "recipe": image_recipe(),
                "image_record": record,
                "estimated_cost_usd": estimated,
                "recovery_cost_plan": plan.to_dict(),
                "run_id": authorization.run_id,
                "git_commit_sha": git_sha,
                "image_build_estimate_only": True,
                "installed_versions_path": INSTALLED_DEPS_PATH,
                "constraints_applied": True,
                "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
                "watchdog_stages": list(watchdog.stages),
            }
    finally:
        watchdog.stop_background_poller(poller)
        watchdog.raise_if_failed()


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
