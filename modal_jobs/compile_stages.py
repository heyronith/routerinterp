"""Bounded FA3 / xLLM compile stage bodies for Modal ``Image.run_function``.

These module-level callables are serialized into image-build layers. They must
not run during local definition validation. Remote execution is out of scope
for T005-B-R4-A ($0).
"""

from __future__ import annotations

import json
import logging
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("routerinterp.compile_stages")

FA3_COMMIT = "e2743ab5b3803bb672b16437ba98a3b1d4576c50"
XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
ARTIFACTS_VOLUME = "routerinterp-artifacts"
ARTIFACTS_MOUNT = "/artifacts"
CONSTRAINTS_REMOTE = "/opt/gpu_constraints.txt"
WHEELS_ROOT = Path(ARTIFACTS_MOUNT) / "wheels"


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
            stream=sys.stdout,
        )


def _resource_diagnostics() -> dict[str, Any]:
    mem = None
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        mem = {
            "ru_maxrss": usage.ru_maxrss,
            "ru_utime": usage.ru_utime,
            "ru_stime": usage.ru_stime,
        }
    except Exception as exc:  # noqa: BLE001 — diagnostics must not abort compile
        mem = {"error": str(exc)}
    loadavg = None
    try:
        loadavg = os.getloadavg()
    except (AttributeError, OSError):
        loadavg = None
    cpu_count = os.cpu_count()
    return {
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "cpu_count": cpu_count,
        "loadavg": loadavg,
        "rusage": mem,
        "env_max_jobs": os.environ.get("MAX_JOBS"),
        "env_nvcc_threads": os.environ.get("NVCC_THREADS"),
        "env_disable_sm80": os.environ.get("FLASH_ATTENTION_DISABLE_SM80"),
        "env_disable_backward": os.environ.get("FLASH_ATTENTION_DISABLE_BACKWARD"),
        "env_stage": os.environ.get("ROUTERINTERP_COMPILE_STAGE"),
    }


def _progress(message: str, **fields: Any) -> None:
    payload = {"message": message, **fields}
    logger.info("compile_progress %s", json.dumps(payload, sort_keys=True, default=str))
    encoded = json.dumps(payload, sort_keys=True, default=str)
    print(f"ROUTERINTERP_COMPILE_PROGRESS {encoded}", flush=True)


def _commit_artifacts_volume() -> None:
    """Explicit Modal volume commit after writing wheel artifacts."""
    try:
        import modal
    except ImportError as exc:  # pragma: no cover — remote image always has modal
        raise RuntimeError("modal SDK required for volume commit") from exc
    _progress("volume_commit_start", volume=ARTIFACTS_VOLUME)
    modal.Volume.from_name(ARTIFACTS_VOLUME, create_if_missing=False).commit()
    _progress("volume_commit_ok", volume=ARTIFACTS_VOLUME)


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(
    path: Path,
    *,
    stage: str,
    filename: str,
    sha256: str,
    source_revision: str,
    package_name: str,
    package_version: str,
    env: dict[str, str],
    volume_committed: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "filename": filename,
        "sha256": sha256,
        "source_revision": source_revision,
        "package_name": package_name,
        "package_version": package_version,
        "env": env,
        "volume_committed": volume_committed,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def _relevant_env() -> dict[str, str]:
    keys = (
        "MAX_JOBS",
        "NVCC_THREADS",
        "FLASH_ATTENTION_DISABLE_SM80",
        "FLASH_ATTENTION_FORCE_BUILD",
        "FLASH_ATTENTION_DISABLE_BACKWARD",
        "TORCH_CUDA_ARCH_LIST",
        "CC",
        "CXX",
        "CUDA_HOME",
    )
    return {key: os.environ[key] for key in keys if key in os.environ}


def _try_reuse_wheel(
    *,
    stage: str,
    revision: str,
    wheel_dir: Path,
) -> Path | None:
    manifest_path = wheel_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if manifest.get("stage") != stage:
        return None
    if manifest.get("source_revision") != revision:
        return None
    if not manifest.get("volume_committed"):
        return None
    expected_env = _relevant_env()
    stored_env = {str(k): str(v) for k, v in dict(manifest.get("env") or {}).items()}
    for key, value in expected_env.items():
        if stored_env.get(key) != value:
            return None
    wheel_path = wheel_dir / str(manifest.get("filename", ""))
    if not wheel_path.is_file():
        return None
    digest = _sha256_file(wheel_path)
    if digest.lower() != str(manifest.get("sha256", "")).lower():
        return None
    return wheel_path


def _pip_install_wheel(wheel_path: Path) -> None:
    _progress("pip_install_wheel", path=str(wheel_path))
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--no-deps", str(wheel_path)],
        env=os.environ.copy(),
    )


def _persist_built_wheel(
    *,
    stage: str,
    revision: str,
    package_name: str,
    package_version: str,
    wheel_dir: Path,
    build_cmd: list[str],
) -> Path:
    """Build a wheel into ``wheel_dir``, record provenance, commit volume."""
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for stale in wheel_dir.glob("*.whl"):
        stale.unlink()
    _progress("wheel_build_start", stage=stage, cmd=build_cmd)
    subprocess.check_call(build_cmd, env=os.environ.copy())
    wheels = sorted(wheel_dir.glob("*.whl"))
    if not wheels:
        raise RuntimeError(f"{stage}: no wheel produced in {wheel_dir}")
    wheel_path = wheels[-1]
    digest = _sha256_file(wheel_path)
    manifest_path = wheel_dir / "manifest.json"
    _write_manifest(
        manifest_path,
        stage=stage,
        filename=wheel_path.name,
        sha256=digest,
        source_revision=revision,
        package_name=package_name,
        package_version=package_version,
        env=_relevant_env(),
        volume_committed=False,
    )
    _commit_artifacts_volume()
    _write_manifest(
        manifest_path,
        stage=stage,
        filename=wheel_path.name,
        sha256=digest,
        source_revision=revision,
        package_name=package_name,
        package_version=package_version,
        env=_relevant_env(),
        volume_committed=True,
    )
    # Second commit so the committed-flag update is durable.
    _commit_artifacts_volume()
    _progress(
        "wheel_persisted",
        stage=stage,
        filename=wheel_path.name,
        sha256=digest,
        source_revision=revision,
    )
    return wheel_path


def compile_fa3_bounded() -> dict[str, Any]:
    """Separately bounded FA3 hopper compile (Image.run_function entrypoint)."""
    _configure_logging()
    started = time.monotonic()
    diagnostics = _resource_diagnostics()
    _progress("fa3_stage_start", diagnostics=diagnostics)
    wheel_dir = WHEELS_ROOT / "fa3"
    reused = _try_reuse_wheel(stage="fa3", revision=FA3_COMMIT, wheel_dir=wheel_dir)
    if reused is not None:
        _progress("fa3_reuse_hit", path=str(reused))
        _pip_install_wheel(reused)
        result = {
            "stage": "fa3",
            "reused": True,
            "wheel": reused.name,
            "elapsed_seconds": time.monotonic() - started,
            "diagnostics": _resource_diagnostics(),
        }
        _progress("fa3_stage_done", **result)
        return result

    _progress("fa3_reuse_miss", compiling=True)
    # Build wheel then install from the persisted artifact (validated reuse path).
    wheel_url = (
        "git+https://github.com/Dao-AILab/flash-attention.git@"
        f"{FA3_COMMIT}#subdirectory=hopper"
    )
    wheel_path = _persist_built_wheel(
        stage="fa3",
        revision=FA3_COMMIT,
        package_name="flash_attn_3",
        package_version="3.0.0",
        wheel_dir=wheel_dir,
        build_cmd=[
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_dir),
            wheel_url,
        ],
    )
    _pip_install_wheel(wheel_path)
    result = {
        "stage": "fa3",
        "reused": False,
        "wheel": wheel_path.name,
        "sha256": _sha256_file(wheel_path),
        "source_revision": FA3_COMMIT,
        "elapsed_seconds": time.monotonic() - started,
        "diagnostics": _resource_diagnostics(),
    }
    _progress("fa3_stage_done", **result)
    return result


def compile_xllm_bounded() -> dict[str, Any]:
    """Separately bounded xLLM editable/CUDA compile (Image.run_function entrypoint)."""
    _configure_logging()
    started = time.monotonic()
    diagnostics = _resource_diagnostics()
    _progress("xllm_stage_start", diagnostics=diagnostics)
    wheel_dir = WHEELS_ROOT / "xllm"
    repo = Path("/opt/xllm-loop")
    reused = _try_reuse_wheel(stage="xllm", revision=XLLM_COMMIT, wheel_dir=wheel_dir)
    if reused is not None:
        _progress("xllm_reuse_hit", path=str(reused))
        if repo.exists():
            shutil.rmtree(repo)
        # Clone for import path / editable layout expectations even on reuse.
        subprocess.check_call(
            ["git", "clone", "https://github.com/ifm-ai/xllm-loop.git", str(repo)],
            env=os.environ.copy(),
        )
        subprocess.check_call(
            ["git", "checkout", XLLM_COMMIT],
            cwd=str(repo),
            env=os.environ.copy(),
        )
        _pip_install_wheel(reused)
        result = {
            "stage": "xllm",
            "reused": True,
            "wheel": reused.name,
            "elapsed_seconds": time.monotonic() - started,
            "diagnostics": _resource_diagnostics(),
        }
        _progress("xllm_stage_done", **result)
        return result

    _progress("xllm_reuse_miss", compiling=True)
    if repo.exists():
        shutil.rmtree(repo)
    subprocess.check_call(
        ["git", "clone", "https://github.com/ifm-ai/xllm-loop.git", str(repo)],
        env=os.environ.copy(),
    )
    subprocess.check_call(
        ["git", "checkout", XLLM_COMMIT],
        cwd=str(repo),
        env=os.environ.copy(),
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
            "-c",
            CONSTRAINTS_REMOTE,
        ],
        cwd=str(repo),
        env=os.environ.copy(),
    )
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for stale in wheel_dir.glob("*.whl"):
        stale.unlink()
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_dir),
            ".",
        ],
        cwd=str(repo),
        env=os.environ.copy(),
    )
    wheels = sorted(wheel_dir.glob("*.whl"))
    if not wheels:
        raise RuntimeError("xllm: no wheel produced")
    wheel_path = wheels[-1]
    digest = _sha256_file(wheel_path)
    manifest_path = wheel_dir / "manifest.json"
    _write_manifest(
        manifest_path,
        stage="xllm",
        filename=wheel_path.name,
        sha256=digest,
        source_revision=XLLM_COMMIT,
        package_name="xllm",
        package_version="unknown",
        env=_relevant_env(),
        volume_committed=False,
    )
    _commit_artifacts_volume()
    _write_manifest(
        manifest_path,
        stage="xllm",
        filename=wheel_path.name,
        sha256=digest,
        source_revision=XLLM_COMMIT,
        package_name="xllm",
        package_version="unknown",
        env=_relevant_env(),
        volume_committed=True,
    )
    _commit_artifacts_volume()
    _pip_install_wheel(wheel_path)
    # Keep repo checkout for PYTHONPATH=/opt/xllm-loop expectations.
    result = {
        "stage": "xllm",
        "reused": False,
        "wheel": wheel_path.name,
        "sha256": digest,
        "source_revision": XLLM_COMMIT,
        "elapsed_seconds": time.monotonic() - started,
        "diagnostics": _resource_diagnostics(),
    }
    _progress("xllm_stage_done", **result)
    return result
