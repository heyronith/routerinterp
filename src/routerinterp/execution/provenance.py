"""Validated experimental run manifests. Unavailable fields must be pending or N/A."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PENDING = "pending"
NOT_APPLICABLE = "not_applicable"

_REQUIRED = (
    "run_id",
    "task_id",
    "git_commit_sha",
    "working_tree_status",
    "model_id",
    "model_revision",
    "dataset_id",
    "dataset_hash",
    "configuration",
    "configuration_hash",
    "random_seeds",
    "python_version",
    "dependency_versions",
    "hardware",
    "precision",
    "resource_settings",
    "started_at",
    "completed_at",
    "execution_status",
    "artifact_paths",
    "artifact_hashes",
    "estimated_cost_usd",
    "measured_cost_usd",
)

_PLACEHOLDERS = {PENDING, NOT_APPLICABLE}


class ManifestError(ValueError):
    """Run manifest is incomplete or invalid."""


@dataclass
class RunManifest:
    run_id: str
    task_id: str
    git_commit_sha: str
    working_tree_status: str
    model_id: str
    model_revision: str
    dataset_id: str
    dataset_hash: str
    configuration: dict[str, Any] | str
    configuration_hash: str
    random_seeds: dict[str, Any]
    python_version: str
    dependency_versions: dict[str, str]
    hardware: str
    precision: str
    resource_settings: dict[str, Any]
    started_at: str
    completed_at: str
    execution_status: str
    artifact_paths: list[str] = field(default_factory=list)
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    estimated_cost_usd: float | str = PENDING
    measured_cost_usd: float | str = PENDING

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def configuration_hash(configuration: dict[str, Any] | str) -> str:
    if isinstance(configuration, str):
        payload = configuration.encode("utf-8")
    else:
        payload = json.dumps(configuration, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def local_git_state(repo: Path | None = None) -> tuple[str, str]:
    """Return (sha, working_tree_status). Never invents a SHA."""
    cwd = repo or Path.cwd()
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return PENDING, PENDING
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return sha, PENDING
    return sha, "dirty" if dirty.strip() else "clean"


def utcnow_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def local_python_and_dependencies() -> tuple[str, dict[str, str]]:
    python_version = sys.version.replace("\n", " ")
    versions: dict[str, str] = {"routerinterp": "0.1.0"}
    try:
        import importlib.metadata as metadata

        for name in ("pytest", "ruff", "modal"):
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = NOT_APPLICABLE
    except Exception:
        versions["dependency_lookup"] = PENDING
    return python_version, versions


def validate_manifest(manifest: RunManifest | dict[str, Any]) -> None:
    data = manifest.to_dict() if isinstance(manifest, RunManifest) else dict(manifest)
    missing = [key for key in _REQUIRED if key not in data]
    if missing:
        raise ManifestError(f"Missing manifest fields: {missing}")
    for key in ("run_id", "task_id"):
        value = data[key]
        if not isinstance(value, str) or not value.strip():
            raise ManifestError(f"{key} must be a non-empty string")
        if value.strip().lower() in _PLACEHOLDERS:
            raise ManifestError(f"{key} cannot be {value!r}")
    for key in (
        "git_commit_sha",
        "model_id",
        "model_revision",
        "dataset_id",
        "dataset_hash",
        "started_at",
        "completed_at",
        "measured_cost_usd",
    ):
        value = data[key]
        if value in ("", None):
            raise ManifestError(
                f"{key} must be a value, '{PENDING}', or '{NOT_APPLICABLE}'"
            )
    status = data["execution_status"]
    allowed_status = {
        "not_started",
        "preflight_blocked",
        "dry_run",
        "running",
        "succeeded",
        "failed",
        PENDING,
        NOT_APPLICABLE,
    }
    if status not in allowed_status:
        raise ManifestError(f"Invalid execution_status: {status!r}")
    if not isinstance(data["random_seeds"], dict):
        raise ManifestError("random_seeds must be an object")
    if not isinstance(data["artifact_paths"], list):
        raise ManifestError("artifact_paths must be a list")
    if not isinstance(data["artifact_hashes"], dict):
        raise ManifestError("artifact_hashes must be an object")


def dump_manifest(manifest: RunManifest, path: Path) -> None:
    validate_manifest(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")


def load_manifest(path: Path) -> RunManifest:
    data = json.loads(path.read_text())
    validate_manifest(data)
    return RunManifest(**data)


def pre_execution_manifest(
    *,
    run_id: str,
    task_id: str,
    configuration: dict[str, Any],
    resource_settings: dict[str, Any],
    estimated_cost_usd: float | str = PENDING,
    repo: Path | None = None,
) -> RunManifest:
    sha, tree = local_git_state(repo)
    python_version, deps = local_python_and_dependencies()
    manifest = RunManifest(
        run_id=run_id,
        task_id=task_id,
        git_commit_sha=sha,
        working_tree_status=tree,
        model_id=PENDING,
        model_revision=PENDING,
        dataset_id=PENDING,
        dataset_hash=PENDING,
        configuration=configuration,
        configuration_hash=configuration_hash(configuration),
        random_seeds={},
        python_version=python_version,
        dependency_versions=deps,
        hardware=PENDING,
        precision=PENDING,
        resource_settings=resource_settings,
        started_at=PENDING,
        completed_at=NOT_APPLICABLE,
        execution_status="not_started",
        artifact_paths=[],
        artifact_hashes={},
        estimated_cost_usd=estimated_cost_usd,
        measured_cost_usd=NOT_APPLICABLE,
    )
    validate_manifest(manifest)
    return manifest
