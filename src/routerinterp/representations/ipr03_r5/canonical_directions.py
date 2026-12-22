"""Load and verify the proposed canonical IPR-03 direction artifacts.

The canonical set is a byte-for-byte copy of the direction exports in the
sealed IPR-03-R5.9 scientific output. Later stages load these files and check
their SHA-256 values against the manifest. They do not regenerate the exports.

The principal scientist accepted this set. Loading still requires the exact
manifest and file hashes. Acceptance is recorded separately and does not
rewrite the sealed canonical files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root

CANONICAL_DIRECTORY = Path("execution_records/ipr_03_canonical_directions")
CANONICAL_MANIFEST = CANONICAL_DIRECTORY / "canonical_manifest.json"
CANONICAL_MANIFEST_SHA256 = (
    "421c4aba1748fd46584bf9c6d7ca8d402f7c2e6dbc148f734d448468f4bea60c"
)
FROZEN_EXPERT_SELECTION = Path(
    "execution_records/ipr_03_r5_1/engineering_expert_selection.json"
)
FROZEN_EXPERT_SELECTION_FILE_SHA256 = (
    "1ec48d7d197bde2180c333421f8c1dee60c61e821d7e475e5f52f7428a6f6e7b"
)
FROZEN_EXPERT_DIRECTION_SHA256 = (
    "6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(array, dtype=np.float64)).tobytes()
    ).hexdigest()


def load_canonical_manifest(root: Path | None = None) -> dict[str, Any]:
    path = Path(root or repo_root()) / CANONICAL_MANIFEST
    if not path.is_file():
        raise PreflightError(f"canonical direction manifest is missing: {path}")
    if sha256_file(path) != CANONICAL_MANIFEST_SHA256:
        raise PreflightError(
            "canonical direction manifest differs from its pinned hash"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def verify_canonical_directions(root: Path | None = None) -> dict[str, Any]:
    """Check every canonical file against the manifest and reject extra files."""
    base = Path(root or repo_root()) / CANONICAL_DIRECTORY
    manifest = load_canonical_manifest(root)
    problems = []
    for item in manifest["files"]:
        path = base / item["path"]
        if not path.is_file():
            problems.append(f"missing {item['path']}")
        elif sha256_file(path) != item["sha256"]:
            problems.append(f"hash differs: {item['path']}")
        elif path.stat().st_size != item["bytes"]:
            problems.append(f"size differs: {item['path']}")
    expected = {item["path"] for item in manifest["files"]}
    actual = {
        str(path.relative_to(base))
        for path in base.rglob("*")
        if path.is_file() and path != base / "canonical_manifest.json"
    }
    extra = sorted(actual - expected)
    if extra:
        problems.append(f"unexpected files: {extra[:10]}")
    seal = json.loads((base / "artifact_seal.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        if item["path"].startswith("directions/") and (
            seal["sha256"].get(item["path"]) != item["sha256"]
        ):
            problems.append(f"differs from source seal: {item['path']}")
    lock = json.loads((base / "artifact_lock.json").read_text(encoding="utf-8"))
    if lock.get("artifact_lock_sha256") != manifest["artifact_lock_sha256"]:
        problems.append("artifact lock digest differs from manifest")
    if problems:
        raise PreflightError(
            "canonical direction artifacts failed verification: "
            + "; ".join(problems[:20])
        )
    return {
        "ok": True,
        "n_files": len(manifest["files"]),
        "n_direction_files": manifest["n_direction_files"],
        "n_direction_arrays": manifest["n_direction_arrays"],
        "manifest_sha256": CANONICAL_MANIFEST_SHA256,
        "artifact_lock_sha256": manifest["artifact_lock_sha256"],
        "status": manifest["status"],
    }


def load_canonical_direction(name: str, root: Path | None = None) -> np.ndarray:
    """Return one verified canonical direction array."""
    verify_canonical_directions(root)
    filename = name if name.endswith(".npy") else f"{name}.npy"
    if "/" in filename or "\\" in filename:
        raise PreflightError("canonical direction name must be a file name")
    path = Path(root or repo_root()) / CANONICAL_DIRECTORY / "directions" / filename
    if not path.is_file():
        raise PreflightError(f"canonical direction is missing: {filename}")
    return np.load(path)


def load_canonical_json(name: str, root: Path | None = None) -> Any:
    """Return one verified canonical JSON direction export."""
    verify_canonical_directions(root)
    filename = name if name.endswith(".json") else f"{name}.json"
    if "/" in filename or "\\" in filename:
        raise PreflightError("canonical direction name must be a file name")
    path = Path(root or repo_root()) / CANONICAL_DIRECTORY / "directions" / filename
    if not path.is_file():
        raise PreflightError(f"canonical direction export is missing: {filename}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen_expert_direction(root: Path | None = None) -> np.ndarray:
    """Load the frozen engineering direction and verify its recorded hashes."""
    path = Path(root or repo_root()) / FROZEN_EXPERT_SELECTION
    if not path.is_file():
        raise PreflightError("frozen engineering expert selection is missing")
    if sha256_file(path) != FROZEN_EXPERT_SELECTION_FILE_SHA256:
        raise PreflightError("frozen engineering expert selection file changed")
    record = json.loads(path.read_text(encoding="utf-8"))
    direction = np.asarray(record["direction"], dtype=np.float64)
    if (
        record.get("direction_sha256") != FROZEN_EXPERT_DIRECTION_SHA256
        or array_sha256(direction) != FROZEN_EXPERT_DIRECTION_SHA256
    ):
        raise PreflightError("frozen engineering direction differs from its hash")
    return direction
