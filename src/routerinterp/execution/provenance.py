"""Validated experimental run manifests.

Status-specific rules:

- pre_execution: identifiers required; git SHA, hashes, timestamps, model and
  dataset fields, artifacts and logs may be pending/not_applicable. Configuration
  hash, if a real hash, must match contents. Costs may be pending or finite.
- completed: git SHA, timestamps (ordered), configuration hash, estimated cost,
  artifact path/hash pairing, and execution logs are required. Measured cost may
  remain pending for billing reconciliation.
- analysis_ready: completed requirements plus measured cost, model/dataset
  hashes, and no pending scientific fields. Pending billing is not analysis-ready.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PENDING = "pending"
NOT_APPLICABLE = "not_applicable"

STAGE_PRE = "pre_execution"
STAGE_COMPLETED = "completed"
STAGE_ANALYSIS = "analysis_ready"

GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")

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
    "manifest_stage",
    "artifact_paths",
    "artifact_hashes",
    "execution_log_path",
    "execution_log_hash",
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
    execution_log_path: str = PENDING
    execution_log_hash: str = PENDING
    manifest_stage: str = STAGE_PRE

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


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _is_placeholder(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() in _PLACEHOLDERS


def _validate_hash(name: str, value: str, pattern: re.Pattern[str]) -> None:
    if not pattern.match(value):
        raise ManifestError(f"Invalid {name} format: {value!r}")


def _validate_cost(name: str, value: Any, *, allow_pending: bool) -> None:
    if _is_placeholder(value):
        if not allow_pending:
            raise ManifestError(f"{name} cannot be pending for this manifest stage")
        return
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"Invalid {name}: {value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ManifestError(f"Invalid {name}: {value!r}")


def _validate_artifacts(data: dict[str, Any], *, required: bool) -> None:
    paths = data["artifact_paths"]
    hashes = data["artifact_hashes"]
    if not isinstance(paths, list):
        raise ManifestError("artifact_paths must be a list")
    if not isinstance(hashes, dict):
        raise ManifestError("artifact_hashes must be an object")
    if not required and not paths and not hashes:
        return
    if set(paths) != set(hashes):
        raise ManifestError("artifact_paths must match artifact_hashes keys")
    for path, digest in hashes.items():
        if not isinstance(path, str) or not path.strip():
            raise ManifestError("artifact path is empty")
        if not isinstance(digest, str) or not SHA256.match(digest):
            raise ManifestError(f"Invalid artifact hash for {path}")


def validate_manifest(manifest: RunManifest | dict[str, Any]) -> None:
    data = manifest.to_dict() if isinstance(manifest, RunManifest) else dict(manifest)
    if "manifest_stage" not in data:
        data["manifest_stage"] = STAGE_PRE
    if "execution_log_path" not in data:
        data["execution_log_path"] = PENDING
    if "execution_log_hash" not in data:
        data["execution_log_hash"] = PENDING
    missing = [key for key in _REQUIRED if key not in data]
    if missing:
        raise ManifestError(f"Missing manifest fields: {missing}")
    for key in ("run_id", "task_id"):
        value = data[key]
        if not isinstance(value, str) or not value.strip():
            raise ManifestError(f"{key} must be a non-empty string")
        if value.strip().lower() in _PLACEHOLDERS:
            raise ManifestError(f"{key} cannot be {value!r}")

    stage = data["manifest_stage"]
    if stage not in {STAGE_PRE, STAGE_COMPLETED, STAGE_ANALYSIS}:
        raise ManifestError(f"Invalid manifest_stage: {stage!r}")

    sha = data["git_commit_sha"]
    if _is_placeholder(sha):
        if stage != STAGE_PRE:
            raise ManifestError("git_commit_sha cannot be pending after execution")
    else:
        _validate_hash("git_commit_sha", sha, GIT_SHA)

    actual_hash = configuration_hash(data["configuration"])
    reported = data["configuration_hash"]
    if _is_placeholder(reported):
        if stage != STAGE_PRE:
            raise ManifestError("configuration_hash cannot be pending after execution")
    else:
        _validate_hash("configuration_hash", reported, SHA256)
        if reported != actual_hash:
            raise ManifestError("Incorrect configuration hash")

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

    allow_pending_measured = stage != STAGE_ANALYSIS
    _validate_cost(
        "estimated_cost_usd",
        data["estimated_cost_usd"],
        allow_pending=stage == STAGE_PRE,
    )
    _validate_cost(
        "measured_cost_usd",
        data["measured_cost_usd"],
        allow_pending=allow_pending_measured,
    )

    artifacts_required = stage in {STAGE_COMPLETED, STAGE_ANALYSIS}
    _validate_artifacts(data, required=artifacts_required)

    log_path = data["execution_log_path"]
    log_hash = data["execution_log_hash"]
    if stage == STAGE_PRE:
        pass
    else:
        if _is_placeholder(log_path) or not str(log_path).strip():
            raise ManifestError("execution_log_path is required after execution")
        if _is_placeholder(log_hash) or not SHA256.match(str(log_hash)):
            raise ManifestError("Invalid execution_log_hash")

    started = data["started_at"]
    completed = data["completed_at"]
    if stage == STAGE_PRE:
        if not _is_placeholder(started):
            _parse_time(str(started))
        if not _is_placeholder(completed) and completed != NOT_APPLICABLE:
            _parse_time(str(completed))
    else:
        if _is_placeholder(started):
            raise ManifestError("started_at is required after execution")
        if _is_placeholder(completed):
            raise ManifestError("completed_at is required after execution")
        start_dt = _parse_time(str(started))
        end_dt = _parse_time(str(completed))
        if end_dt < start_dt:
            raise ManifestError("completed_at precedes started_at")

    if stage == STAGE_ANALYSIS:
        if status != "succeeded":
            raise ManifestError("analysis-ready manifests require succeeded status")
        for key in ("model_id", "model_revision", "dataset_id", "dataset_hash"):
            value = data[key]
            if _is_placeholder(value):
                raise ManifestError(
                    f"Incomplete analysis-ready manifest: {key} is pending"
                )
        if not SHA256.match(str(data["dataset_hash"])):
            raise ManifestError("Invalid dataset_hash format")
        if _is_placeholder(data["measured_cost_usd"]):
            raise ManifestError(
                "Pending billing reconciliation is not analysis-ready"
            )


def dump_manifest(manifest: RunManifest, path: Path) -> None:
    validate_manifest(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")


def load_manifest(path: Path) -> RunManifest:
    data = json.loads(path.read_text())
    data.setdefault("manifest_stage", STAGE_PRE)
    data.setdefault("execution_log_path", PENDING)
    data.setdefault("execution_log_hash", PENDING)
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
    if sha != PENDING and not GIT_SHA.match(sha):
        sha = PENDING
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
        execution_log_path=PENDING,
        execution_log_hash=PENDING,
        manifest_stage=STAGE_PRE,
    )
    validate_manifest(manifest)
    return manifest
