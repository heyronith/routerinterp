"""Bounded FA3 / xLLM compile stage bodies for Modal ``Image.run_function``.

These module-level callables are serialized into image-build layers. They must
not run during local definition validation. Remote execution is out of scope
for T005-B-R4-A-R1 ($0).
"""

from __future__ import annotations

import json
import logging
import os
import resource
import shutil
import subprocess
import sys
import threading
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
    disk = None
    try:
        usage_disk = shutil.disk_usage("/")
        disk = {
            "total": usage_disk.total,
            "used": usage_disk.used,
            "free": usage_disk.free,
        }
    except OSError as exc:
        disk = {"error": str(exc)}
    return {
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "cpu_count": os.cpu_count(),
        "loadavg": loadavg,
        "rusage": mem,
        "disk": disk,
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


def _start_diagnostics_poller(
    *, interval_seconds: float | None = None
) -> tuple[threading.Event, threading.Thread]:
    if interval_seconds is None:
        raw = os.environ.get("ROUTERINTERP_DIAGNOSTICS_INTERVAL_SECONDS", "30")
        try:
            interval_seconds = float(raw)
        except ValueError:
            interval_seconds = 30.0
    stop_event = threading.Event()

    def _loop() -> None:
        while not stop_event.wait(max(1.0, interval_seconds)):
            _progress("resource_diagnostics", diagnostics=_resource_diagnostics())

    thread = threading.Thread(
        target=_loop, name="compile-diagnostics", daemon=True
    )
    thread.start()
    return stop_event, thread


def _stop_diagnostics_poller(
    stop_event: threading.Event, thread: threading.Thread
) -> None:
    stop_event.set()
    thread.join(timeout=1.0)


def _commit_artifacts_volume() -> None:
    try:
        import modal
    except ImportError as exc:  # pragma: no cover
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
        "CMAKE_BUILD_PARALLEL_LEVEL",
    )
    return {key: os.environ[key] for key in keys if key in os.environ}


def _collect_fingerprints(source_revision: str) -> dict[str, str]:
    try:
        from routerinterp.models.wheels import collect_build_fingerprints

        return collect_build_fingerprints(
            source_revision=source_revision, env=_relevant_env()
        )
    except ImportError:
        return {
            "python": (
                f"{sys.version_info.major}.{sys.version_info.minor}."
                f"{sys.version_info.micro}"
            ),
            "pytorch": "unknown",
            "cuda": "unknown",
            "compiler_cc": os.environ.get("CC", "unknown"),
            "compiler_cxx": os.environ.get("CXX", "unknown"),
            "abi": "unknown",
            "source_revision": source_revision,
            "build_configuration": "unknown",
        }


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
    fingerprints: dict[str, str],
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
        "fingerprints": fingerprints,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def _fingerprints_match(
    stored: dict[str, Any], expected: dict[str, str]
) -> bool:
    for key, value in expected.items():
        if str(stored.get(key)) != str(value):
            return False
    return True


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
    expected_fp = _collect_fingerprints(revision)
    stored_fp = dict(manifest.get("fingerprints") or {})
    if not stored_fp:
        return None
    # Require matching build configuration + source revision at minimum.
    for key in ("source_revision", "build_configuration", "python", "pytorch", "cuda"):
        if str(stored_fp.get(key)) != str(expected_fp.get(key)):
            return None
    if not _fingerprints_match(
        stored_fp,
        {
            "compiler_cc": expected_fp["compiler_cc"],
            "compiler_cxx": expected_fp["compiler_cxx"],
        },
    ):
        return None
    wheel_path = wheel_dir / str(manifest.get("filename", ""))
    if not wheel_path.is_file():
        return None
    digest = _sha256_file(wheel_path)
    if digest.lower() != str(manifest.get("sha256", "")).lower():
        return None
    return wheel_path


def _pip_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PIP_PROGRESS_BAR", "on")
    env.setdefault("VERBOSE", "1")
    return env


def _pip_install_wheel(wheel_path: Path, *, no_deps: bool = True) -> None:
    _progress("pip_install_wheel", path=str(wheel_path), no_deps=no_deps)
    cmd = [sys.executable, "-m", "pip", "install", "-v", str(wheel_path)]
    if no_deps:
        cmd.insert(4, "--no-deps")
    subprocess.check_call(cmd, env=_pip_env())


def _pip_install_requirements(repo: Path) -> None:
    _progress("pip_install_requirements", path=str(repo / "requirements.txt"))
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-v",
            "-r",
            "requirements.txt",
            "-c",
            CONSTRAINTS_REMOTE,
        ],
        cwd=str(repo),
        env=_pip_env(),
    )


def _persist_built_wheel(
    *,
    stage: str,
    revision: str,
    package_name: str,
    package_version: str,
    wheel_dir: Path,
    build_cmd: list[str],
    cwd: str | None = None,
) -> Path:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for stale in wheel_dir.glob("*.whl"):
        stale.unlink()
    fingerprints = _collect_fingerprints(revision)
    _progress(
        "wheel_build_start",
        stage=stage,
        cmd=build_cmd,
        fingerprints=fingerprints,
    )
    subprocess.check_call(build_cmd, env=_pip_env(), cwd=cwd)
    wheels = sorted(wheel_dir.glob("*.whl"))
    if not wheels:
        raise RuntimeError(f"{stage}: no wheel produced in {wheel_dir}")
    wheel_path = wheels[-1]
    digest = _sha256_file(wheel_path)
    manifest_path = wheel_dir / "manifest.json"
    common = dict(
        stage=stage,
        filename=wheel_path.name,
        sha256=digest,
        source_revision=revision,
        package_name=package_name,
        package_version=package_version,
        env=_relevant_env(),
        fingerprints=fingerprints,
    )
    _write_manifest(manifest_path, volume_committed=False, **common)
    _commit_artifacts_volume()
    _write_manifest(manifest_path, volume_committed=True, **common)
    _commit_artifacts_volume()
    _progress(
        "wheel_persisted",
        stage=stage,
        filename=wheel_path.name,
        sha256=digest,
        source_revision=revision,
        fingerprints=fingerprints,
    )
    return wheel_path


def _ensure_xllm_repo(repo: Path) -> None:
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


def compile_fa3_bounded() -> dict[str, Any]:
    """Separately bounded FA3 hopper compile (Image.run_function entrypoint)."""
    _configure_logging()
    started = time.monotonic()
    stop_event, diag_thread = _start_diagnostics_poller()
    try:
        diagnostics = _resource_diagnostics()
        _progress("fa3_stage_start", diagnostics=diagnostics)
        wheel_dir = WHEELS_ROOT / "fa3"
        reused = _try_reuse_wheel(
            stage="fa3", revision=FA3_COMMIT, wheel_dir=wheel_dir
        )
        if reused is not None:
            _progress("fa3_reuse_hit", path=str(reused))
            _pip_install_wheel(reused)
            result = {
                "stage": "fa3",
                "reused": True,
                "wheel": reused.name,
                "elapsed_seconds": time.monotonic() - started,
                "diagnostics": _resource_diagnostics(),
                "fingerprints": _collect_fingerprints(FA3_COMMIT),
            }
            _progress("fa3_stage_done", **result)
            return result

        _progress("fa3_reuse_miss", compiling=True)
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
                "-v",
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
            "fingerprints": _collect_fingerprints(FA3_COMMIT),
        }
        _progress("fa3_stage_done", **result)
        return result
    finally:
        _stop_diagnostics_poller(stop_event, diag_thread)


def compile_xllm_bounded() -> dict[str, Any]:
    """Separately bounded xLLM editable/CUDA compile (Image.run_function entrypoint)."""
    _configure_logging()
    started = time.monotonic()
    stop_event, diag_thread = _start_diagnostics_poller()
    try:
        diagnostics = _resource_diagnostics()
        _progress("xllm_stage_start", diagnostics=diagnostics)
        wheel_dir = WHEELS_ROOT / "xllm"
        repo = Path("/opt/xllm-loop")
        reused = _try_reuse_wheel(
            stage="xllm", revision=XLLM_COMMIT, wheel_dir=wheel_dir
        )
        if reused is not None:
            _progress("xllm_reuse_hit", path=str(reused))
            _ensure_xllm_repo(repo)
            # Cached wheel installs must still install required dependencies.
            _pip_install_requirements(repo)
            _pip_install_wheel(reused, no_deps=True)
            result = {
                "stage": "xllm",
                "reused": True,
                "wheel": reused.name,
                "dependencies_installed": True,
                "elapsed_seconds": time.monotonic() - started,
                "diagnostics": _resource_diagnostics(),
                "fingerprints": _collect_fingerprints(XLLM_COMMIT),
            }
            _progress("xllm_stage_done", **result)
            return result

        _progress("xllm_reuse_miss", compiling=True)
        _ensure_xllm_repo(repo)
        _pip_install_requirements(repo)
        wheel_path = _persist_built_wheel(
            stage="xllm",
            revision=XLLM_COMMIT,
            package_name="xllm",
            package_version="unknown",
            wheel_dir=wheel_dir,
            cwd=str(repo),
            build_cmd=[
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "-v",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                str(wheel_dir),
                ".",
            ],
        )
        _pip_install_wheel(wheel_path)
        result = {
            "stage": "xllm",
            "reused": False,
            "wheel": wheel_path.name,
            "sha256": _sha256_file(wheel_path),
            "source_revision": XLLM_COMMIT,
            "elapsed_seconds": time.monotonic() - started,
            "diagnostics": _resource_diagnostics(),
            "fingerprints": _collect_fingerprints(XLLM_COMMIT),
        }
        _progress("xllm_stage_done", **result)
        return result
    finally:
        _stop_diagnostics_poller(stop_event, diag_thread)
