"""Compiled wheel artifact provenance, integrity, and validated reuse."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FINGERPRINT_KEYS = (
    "python",
    "pytorch",
    "cuda",
    "compiler_cc",
    "compiler_cxx",
    "abi",
    "source_revision",
    "build_configuration",
)


@dataclass(frozen=True)
class WheelManifest:
    """Provenance record for a persisted compile-stage wheel."""

    stage: str
    filename: str
    sha256: str
    source_revision: str
    package_name: str
    package_version: str
    env: Mapping[str, str]
    volume_committed: bool
    fingerprints: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WheelManifest:
        return cls(
            stage=str(data["stage"]),
            filename=str(data["filename"]),
            sha256=str(data["sha256"]),
            source_revision=str(data["source_revision"]),
            package_name=str(data["package_name"]),
            package_version=str(data["package_version"]),
            env={str(k): str(v) for k, v in dict(data.get("env") or {}).items()},
            volume_committed=bool(data.get("volume_committed", False)),
            fingerprints={
                str(k): str(v) for k, v in dict(data.get("fingerprints") or {}).items()
            },
        )


def build_configuration_fingerprint(env: Mapping[str, str]) -> str:
    """Stable hash of compile-relevant environment configuration."""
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
    payload = {key: str(env.get(key, "")) for key in keys}
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def collect_build_fingerprints(
    *,
    source_revision: str,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Collect Python / PyTorch / CUDA / compiler / ABI / revision fingerprints."""
    env_map = dict(env) if env is not None else dict(os.environ)
    fingerprints: dict[str, str] = {
        "python": (
            f"{sys.version_info.major}.{sys.version_info.minor}."
            f"{sys.version_info.micro}"
        ),
        "pytorch": "unknown",
        "cuda": "unknown",
        "compiler_cc": str(env_map.get("CC", "unknown")),
        "compiler_cxx": str(env_map.get("CXX", "unknown")),
        "abi": "unknown",
        "source_revision": source_revision,
        "build_configuration": build_configuration_fingerprint(env_map),
    }
    try:
        import torch

        fingerprints["pytorch"] = str(getattr(torch, "__version__", "unknown"))
        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
        fingerprints["cuda"] = str(cuda_ver)
        try:
            from torch.utils.cpp_extension import (
                get_compiler_abi_compatibility_and_version,
            )

            abi = get_compiler_abi_compatibility_and_version("g++")
            fingerprints["abi"] = json.dumps(abi, sort_keys=True, default=str)
        except Exception as exc:  # noqa: BLE001 — record failure, do not abort
            fingerprints["abi"] = f"unavailable:{exc}"
    except Exception as exc:  # noqa: BLE001
        fingerprints["pytorch"] = f"unavailable:{exc}"
    # Prefer nvcc release when CUDA_HOME is set.
    cuda_home = env_map.get("CUDA_HOME") or os.environ.get("CUDA_HOME")
    if cuda_home:
        nvcc = Path(cuda_home) / "bin" / "nvcc"
        if nvcc.is_file():
            try:
                proc = subprocess.run(
                    [str(nvcc), "--version"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                for line in proc.stdout.splitlines():
                    if "release" in line.lower():
                        fingerprints["cuda"] = line.strip()
                        break
            except OSError:
                pass
    return fingerprints


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: WheelManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def load_manifest(path: Path) -> WheelManifest:
    return WheelManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))


def validate_wheel_artifact(
    wheel_path: Path,
    manifest: WheelManifest,
    *,
    expected_stage: str,
    expected_revision: str,
    expected_env: Mapping[str, str] | None = None,
    expected_fingerprints: Mapping[str, str] | None = None,
    require_volume_commit: bool = True,
    require_fingerprints: bool = True,
) -> None:
    """Raise ``ValueError`` when integrity or provenance checks fail."""
    if not wheel_path.is_file():
        raise ValueError(f"wheel missing: {wheel_path}")
    if manifest.stage != expected_stage:
        raise ValueError(f"stage mismatch: {manifest.stage!r} != {expected_stage!r}")
    if manifest.source_revision != expected_revision:
        raise ValueError(
            f"source revision mismatch: {manifest.source_revision!r} != "
            f"{expected_revision!r}"
        )
    if require_volume_commit and not manifest.volume_committed:
        raise ValueError("wheel manifest missing explicit volume commit")
    if wheel_path.name != manifest.filename:
        raise ValueError(
            f"filename mismatch: {wheel_path.name!r} != {manifest.filename!r}"
        )
    digest = sha256_file(wheel_path)
    if digest.lower() != manifest.sha256.lower():
        raise ValueError(f"sha256 mismatch: {digest} != {manifest.sha256}")
    if expected_env is not None:
        for key, value in expected_env.items():
            if str(manifest.env.get(key)) != str(value):
                raise ValueError(
                    f"env mismatch for {key}: "
                    f"{manifest.env.get(key)!r} != {value!r}"
                )
    if require_fingerprints:
        missing = [key for key in FINGERPRINT_KEYS if key not in manifest.fingerprints]
        if missing:
            raise ValueError(f"wheel fingerprints missing keys: {missing}")
        if str(manifest.fingerprints.get("source_revision")) != expected_revision:
            raise ValueError("fingerprint source_revision mismatch")
    if expected_fingerprints is not None:
        for key, value in expected_fingerprints.items():
            if str(manifest.fingerprints.get(key)) != str(value):
                raise ValueError(
                    f"fingerprint mismatch for {key}: "
                    f"{manifest.fingerprints.get(key)!r} != {value!r}"
                )


def can_reuse_wheel(
    wheel_path: Path,
    manifest_path: Path,
    *,
    expected_stage: str,
    expected_revision: str,
    expected_env: Mapping[str, str] | None = None,
    expected_fingerprints: Mapping[str, str] | None = None,
) -> bool:
    if not wheel_path.is_file() or not manifest_path.is_file():
        return False
    try:
        manifest = load_manifest(manifest_path)
        validate_wheel_artifact(
            wheel_path,
            manifest,
            expected_stage=expected_stage,
            expected_revision=expected_revision,
            expected_env=expected_env,
            expected_fingerprints=expected_fingerprints,
            require_volume_commit=True,
            require_fingerprints=True,
        )
    except (OSError, ValueError, json.JSONDecodeError, KeyError, TypeError):
        return False
    return True
