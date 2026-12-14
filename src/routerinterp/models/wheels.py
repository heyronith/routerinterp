"""Compiled wheel artifact provenance, integrity, and validated reuse."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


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
        )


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
    require_volume_commit: bool = True,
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
                    f"env mismatch for {key}: {manifest.env.get(key)!r} != {value!r}"
                )


def can_reuse_wheel(
    wheel_path: Path,
    manifest_path: Path,
    *,
    expected_stage: str,
    expected_revision: str,
    expected_env: Mapping[str, str] | None = None,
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
            require_volume_commit=True,
        )
    except (OSError, ValueError, json.JSONDecodeError, KeyError, TypeError):
        return False
    return True
