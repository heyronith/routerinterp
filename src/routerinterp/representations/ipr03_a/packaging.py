"""Authoritative production packaging for the exploratory pilot."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.models.remote_config import REQUIRED_REMOTE_CONFIGS
from routerinterp.representations.ipr03_a.sampling import select_exploratory_sample
from routerinterp.representations.ipr03_a.spec import (
    CALIBRATION_CARRIED_ROOT,
    CONTROL_DIR,
    ENSEMBLE_FAMILIES,
    EXPLORATORY_ENSEMBLE_SIZE,
    FN2_LOCK_PATH,
    INTEGRATION_P2F1_PATH,
    INTEGRATION_P2F2_FAILURE_PATH,
    INTEGRATION_P2F2_PATH,
    MEMBERSHIP_PATH,
    NATURAL_CONTRAST_PATH,
    ORIGINAL_PROSPECTIVE_CLOSEOUT,
    RELATIVE_DOSE_CLOSEOUT,
    SAMPLE_RECORD_IDS_SHA256,
    T011_PROBES_PATH,
)
from routerinterp.representations.ipr03_r5.canonical_directions import (
    load_canonical_manifest,
    sha256_file,
    verify_canonical_directions,
)
from routerinterp.representations.remote_fs import FORBIDDEN_REMOTE_PATHS

RUNTIME_SOURCE_TREES = (
    "src/routerinterp",
    "modal_jobs",
)
RUNTIME_CONFIG_FILES = (
    "pyproject.toml",
    "configs/dataset.toml",
    "configs/dataset_qc.toml",
    "configs/model.toml",
    *REQUIRED_REMOTE_CONFIGS,
)
CANONICAL_MANIFEST_REL = (
    "execution_records/ipr_03_canonical_directions/canonical_manifest.json"
)
N_CANONICAL_MANIFEST_FILES = 216
EXCLUDED_SECRET_PATHS = (
    "configs/authorizations.toml",
    ".env",
    "credentials.json",
)


def _forbidden(rel: str) -> bool:
    lowered = rel.replace("\\", "/")
    return (
        lowered in FORBIDDEN_REMOTE_PATHS
        or lowered in EXCLUDED_SECRET_PATHS
        or "test_sealed" in lowered
        or "/test/" in f"/{lowered}/"
        or lowered.endswith(".env")
        or "authorizations.toml" in lowered
    )


def _file_record(base: Path, rel: str) -> dict[str, Any]:
    path = base / rel
    if not path.is_file():
        raise PreflightError(f"production package file is missing: {rel}")
    if _forbidden(rel):
        raise PreflightError(f"production package refuses forbidden path: {rel}")
    return {
        "path": rel,
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _iter_source_files(base: Path) -> list[str]:
    rows: list[str] = []
    for tree in RUNTIME_SOURCE_TREES:
        root = base / tree
        if not root.is_dir():
            raise PreflightError(f"production source tree is missing: {tree}")
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            rel = str(path.relative_to(base))
            if _forbidden(rel):
                continue
            rows.append(rel)
    return rows


def canonical_package_files(root: Path | None = None) -> list[str]:
    base = Path(root or repo_root())
    manifest = load_canonical_manifest(base)
    files = [CANONICAL_MANIFEST_REL]
    for item in manifest["files"]:
        files.append(f"execution_records/ipr_03_canonical_directions/{item['path']}")
    if len(manifest["files"]) != N_CANONICAL_MANIFEST_FILES:
        raise PreflightError(
            "canonical manifest does not list the locked 216 artifacts"
        )
    return files


def control_package_files(root: Path | None = None) -> list[str]:
    base = Path(root or repo_root())
    files = [f"{CONTROL_DIR}/control_manifest.json"]
    for family in ENSEMBLE_FAMILIES:
        files.append(f"{CONTROL_DIR}/{family}.json")
        for index in range(EXPLORATORY_ENSEMBLE_SIZE):
            files.append(f"{CONTROL_DIR}/{family}__{index:02d}.npy")
    missing = [rel for rel in files if not (base / rel).is_file()]
    if missing:
        raise PreflightError(
            "control package is incomplete: " + ", ".join(missing[:8])
        )
    return files


def calibration_package_files(root: Path | None = None) -> list[str]:
    base = Path(root or repo_root())
    carried = sorted(
        (base / CALIBRATION_CARRIED_ROOT).glob("chunk_carried_bf16_incumbent_*.json")
    )
    files = [str(path.relative_to(base)) for path in carried]
    if len(files) != 16:
        raise PreflightError(
            f"calibration carried-state archive has {len(files)} chunks, expected 16"
        )
    return files


def artifact_package_files(root: Path | None = None) -> list[str]:
    files = [
        FN2_LOCK_PATH,
        MEMBERSHIP_PATH,
        T011_PROBES_PATH,
        "execution_records/t011/artifact_hashes.json",
        NATURAL_CONTRAST_PATH,
        INTEGRATION_P2F1_PATH,
        INTEGRATION_P2F2_PATH,
        INTEGRATION_P2F2_FAILURE_PATH,
        ORIGINAL_PROSPECTIVE_CLOSEOUT,
        RELATIVE_DOSE_CLOSEOUT,
        "execution_records/ipr_03_relative/production/CLOSEOUT.md",
        "execution_records/ipr_03_relative/production/classification.json",
        "execution_records/ipr_03_prelaunch/validation_evaluation_plan.json",
        *canonical_package_files(root),
        *control_package_files(root),
        *calibration_package_files(root),
    ]
    return files


def production_packaging_manifest(root: Path | None = None) -> dict[str, Any]:
    """Single authoritative file inventory for Modal and the isolated replica."""
    base = Path(root or repo_root())
    paths: list[str] = []
    seen: set[str] = set()
    for rel in (
        *RUNTIME_CONFIG_FILES,
        *_iter_source_files(base),
        *artifact_package_files(base),
    ):
        if rel in seen:
            continue
        seen.add(rel)
        paths.append(rel)
    records = [_file_record(base, rel) for rel in paths]
    canonical = canonical_package_files(base)
    return {
        "ok": True,
        "schema": "ipr03_a_production_packaging_manifest_v1",
        "n_files": len(records),
        "n_canonical_manifest_files": N_CANONICAL_MANIFEST_FILES,
        "n_canonical_package_files": len(canonical),
        "canonical_manifest": CANONICAL_MANIFEST_REL,
        "files": records,
        "excluded": list(EXCLUDED_SECRET_PATHS) + list(FORBIDDEN_REMOTE_PATHS),
        "sealed_test_data_forbidden": True,
        "authorization_secrets_forbidden": True,
    }


def required_runtime_files(root: Path | None = None) -> list[str]:
    return [item["path"] for item in production_packaging_manifest(root)["files"]]


def verify_production_package(root: Path | None = None) -> dict[str, Any]:
    """Verify every packaged path, size and SHA-256. Fail closed."""
    base = Path(root or repo_root())
    manifest = production_packaging_manifest(base)
    problems: list[str] = []
    for item in manifest["files"]:
        path = base / item["path"]
        if not path.is_file():
            problems.append(f"missing {item['path']}")
            continue
        if int(path.stat().st_size) != int(item["bytes"]):
            problems.append(f"size differs: {item['path']}")
        if sha256_file(path) != item["sha256"]:
            problems.append(f"hash differs: {item['path']}")
        if _forbidden(item["path"]):
            problems.append(f"forbidden {item['path']}")
    canonical = verify_canonical_directions(base)
    if canonical["n_files"] != N_CANONICAL_MANIFEST_FILES:
        problems.append("canonical verification did not cover 216 artifacts")
    sample = select_exploratory_sample(base)
    if sample["record_ids_sha256"] != SAMPLE_RECORD_IDS_SHA256:
        problems.append("sample record-id hash differs from the pin")
    if problems:
        raise PreflightError(
            "production package verification failed: " + "; ".join(problems[:20])
        )
    return {
        **manifest,
        "canonical_verification": canonical,
        "n_calibration_carried_chunks": 16,
        "sample_record_ids_sha256": sample["record_ids_sha256"],
        "paid_execution_authorized": False,
    }


def verify_remote_packaging(root: Path | None = None) -> dict[str, Any]:
    """Compatibility wrapper around the authoritative production package."""
    verified = verify_production_package(root)
    required = [item["path"] for item in verified["files"]]
    return {
        "ok": True,
        "n_required_files": verified["n_files"],
        "required_files": required,
        "n_canonical_manifest_files": verified["n_canonical_manifest_files"],
        "n_canonical_package_files": verified["n_canonical_package_files"],
        "missing": [],
        "forbidden_listed": [],
        "n_calibration_carried_chunks": verified["n_calibration_carried_chunks"],
        "sample_record_ids_sha256": verified["sample_record_ids_sha256"],
        "files": verified["files"],
        "payload_supplied": [
            "git_commit_sha",
            "validation prompt texts from the launch payload, not test_sealed",
            "record-id and text-hash authentication of the 24 locked prompts",
        ],
        "local_only_not_in_image": [
            "data/prepared/development/records.jsonl",
            "configs/authorizations.toml",
        ],
        "forbidden_in_image": list(FORBIDDEN_REMOTE_PATHS),
        "sealed_test_data_forbidden": True,
        "paid_execution_authorized": False,
    }


def construct_isolated_replica(
    dest: Path,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Copy the isolated replica exclusively from the production manifest."""
    base = Path(root or repo_root())
    replica = Path(dest)
    replica.mkdir(parents=True, exist_ok=True)
    manifest = production_packaging_manifest(base)
    for item in manifest["files"]:
        source = base / item["path"]
        target = replica / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    replica_manifest = production_packaging_manifest(replica)
    if [item["path"] for item in replica_manifest["files"]] != [
        item["path"] for item in manifest["files"]
    ]:
        raise PreflightError("replica inventory differs from the production manifest")
    for source_item, replica_item in zip(
        manifest["files"], replica_manifest["files"], strict=True
    ):
        if (
            source_item["sha256"] != replica_item["sha256"]
            or source_item["bytes"] != replica_item["bytes"]
        ):
            raise PreflightError(
                f"replica artifact differs from the production package: "
                f"{source_item['path']}"
            )
    extras = [
        str(path.relative_to(replica))
        for path in replica.rglob("*")
        if path.is_file()
        and str(path.relative_to(replica))
        not in {item["path"] for item in manifest["files"]}
    ]
    if extras:
        raise PreflightError(
            "replica contains files outside the production manifest: "
            + ", ".join(extras[:8])
        )
    sealed = [
        str(path.relative_to(replica))
        for path in replica.rglob("*")
        if path.is_file() and _forbidden(str(path.relative_to(replica)))
    ]
    if sealed:
        raise PreflightError("replica contains sealed-test or secret files")
    return {
        "ok": True,
        "replica": str(replica),
        "n_files": manifest["n_files"],
        "constructed_from_production_manifest": True,
    }


def isolated_replica_env(replica: Path, *, original_root: Path) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "ROUTERINTERP_ROOT"}
    }
    env["ROUTERINTERP_ROOT"] = str(replica)
    env["PYTHONPATH"] = str(replica / "src")
    env["PYTHONNOUSERSITE"] = "1"
    env["IPR03_A_REPLICA_ORIGINAL_ROOT"] = str(original_root)
    return env


def verify_isolated_replica(root: Path | None = None) -> dict[str, Any]:
    """Build a replica from the production manifest and run production loaders."""
    base = Path(root or repo_root())
    packaging = verify_production_package(base)
    with tempfile.TemporaryDirectory(prefix="ipr03-a-replica-") as tmp:
        replica = Path(tmp) / "replica"
        constructed = construct_isolated_replica(replica, root=base)
        env = isolated_replica_env(replica, original_root=base)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "routerinterp.representations.ipr03_a.replica_load",
            ],
            cwd=str(replica),
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise PreflightError(
                "isolated replica dependency loading failed: "
                + (completed.stderr or completed.stdout)[-2000:]
            )
        replica_check = verify_production_package(replica)
        log = {
            "ok": True,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "returncode": completed.returncode,
        }
    if replica_check["sample_record_ids_sha256"] != SAMPLE_RECORD_IDS_SHA256:
        raise PreflightError("replica sample hash differs from the pin")
    return {
        "ok": True,
        "n_required_files": packaging["n_files"],
        "replica_n_required_files": replica_check["n_files"],
        "n_canonical_manifest_files": packaging["n_canonical_manifest_files"],
        "n_calibration_carried_chunks": packaging["n_calibration_carried_chunks"],
        "sealed_test_absent": True,
        "sample_record_ids_sha256": SAMPLE_RECORD_IDS_SHA256,
        "executed_dependency_loading": True,
        "constructed_from_production_manifest": constructed[
            "constructed_from_production_manifest"
        ],
        "original_repository_fallback_prohibited": True,
        "replica_log": log,
        "paid_execution_authorized": False,
    }


def write_packaging_inventory(
    dest: Path,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    verified = verify_production_package(root)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(verified, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return verified


def verify_packaging_hashes(
    inventory: dict[str, Any] | None = None,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Recompute path, size and SHA-256 for every packaged artifact."""
    base = Path(root or repo_root())
    manifest = inventory or production_packaging_manifest(base)
    mismatches: list[dict[str, Any]] = []
    for item in manifest["files"]:
        path = base / item["path"]
        observed = {
            "path": item["path"],
            "exists": path.is_file(),
            "bytes": int(path.stat().st_size) if path.is_file() else None,
            "sha256": sha256_file(path) if path.is_file() else None,
        }
        if (
            not observed["exists"]
            or observed["bytes"] != int(item["bytes"])
            or observed["sha256"] != item["sha256"]
        ):
            mismatches.append(
                {
                    "path": item["path"],
                    "expected_bytes": item["bytes"],
                    "expected_sha256": item["sha256"],
                    **observed,
                }
            )
    if mismatches:
        raise PreflightError(
            "production package hash verification failed: "
            + ", ".join(row["path"] for row in mismatches[:8])
        )
    canonical_paths = [
        item["path"]
        for item in manifest["files"]
        if str(item["path"]).startswith(
            "execution_records/ipr_03_canonical_directions/"
        )
    ]
    return {
        "ok": True,
        "n_files": len(manifest["files"]),
        "n_canonical_package_files": len(canonical_paths),
        "n_canonical_manifest_files": N_CANONICAL_MANIFEST_FILES,
        "all_paths_present": True,
        "all_sizes_match": True,
        "all_sha256_match": True,
        "sealed_test_excluded": all(
            "test_sealed" not in str(item["path"]) for item in manifest["files"]
        ),
        "authorization_secrets_excluded": all(
            str(item["path"]) not in EXCLUDED_SECRET_PATHS
            for item in manifest["files"]
        ),
        "files": [
            {
                "path": item["path"],
                "bytes": item["bytes"],
                "sha256": item["sha256"],
            }
            for item in manifest["files"]
        ],
        "paid_execution_authorized": False,
    }
