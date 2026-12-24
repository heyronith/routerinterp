"""Archive calibration checkpoint contents for independent verification."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prospective.spec import (
    ARCHIVED_CHECKPOINT_DIR,
    CALIBRATION_CHECKPOINT_DIR,
    RETRIEVED_FILE_HASHES_PATH,
)

CHECKPOINT_HASH_PREFIX = "outputs/checkpoints/"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_checkpoint_hashes(root: Path | None = None) -> dict[str, str]:
    root = Path(root) if root is not None else repo_root()
    payload = json.loads(
        (root / RETRIEVED_FILE_HASHES_PATH).read_text(encoding="utf-8")
    )
    expected: dict[str, str] = {}
    for key, digest in dict(payload.get("sha256") or {}).items():
        if not str(key).startswith(CHECKPOINT_HASH_PREFIX):
            continue
        name = str(key)[len(CHECKPOINT_HASH_PREFIX) :]
        if name.endswith(".lock"):
            continue
        expected[name] = str(digest)
    if "checkpoint_manifest.json" not in expected:
        raise PreflightError("retrieved hashes lack checkpoint_manifest.json")
    return expected


def archive_calibration_checkpoints(root: Path | None = None) -> dict[str, Any]:
    """Copy checkpoint contents so verification does not require recomputation."""
    root = Path(root) if root is not None else repo_root()
    source = root / CALIBRATION_CHECKPOINT_DIR
    dest = root / ARCHIVED_CHECKPOINT_DIR
    expected = expected_checkpoint_hashes(root)
    dest.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        for path in sorted(source.iterdir()):
            if not path.is_file() or path.name.endswith(".lock"):
                continue
            shutil.copy2(path, dest / path.name)
    files: dict[str, str] = {}
    for name, digest in sorted(expected.items()):
        target = dest / name
        if not target.is_file():
            raise PreflightError(f"archived checkpoint is missing: {name}")
        observed = _sha256(target)
        if observed != digest:
            raise PreflightError(f"archived checkpoint hash mismatch: {name}")
        files[name] = observed
        source_file = source / name
        if source_file.is_file() and _sha256(source_file) != observed:
            raise PreflightError(
                f"archived checkpoint differs from retrieved source: {name}"
            )
    extra = sorted(
        path.name
        for path in dest.iterdir()
        if path.is_file()
        and path.name not in files
        and path.name != "archive_hashes.json"
        and not path.name.endswith(".lock")
    )
    if extra:
        raise PreflightError(
            "archived checkpoints contain unexpected files: " + ", ".join(extra)
        )
    n_jacobian = sum(1 for name in files if name.startswith("chunk_jacobian_"))
    n_carried = sum(1 for name in files if name.startswith("chunk_carried_"))
    required = {
        "chunk_policy_gradient_verification.json",
        "chunk_numerical_policy_comparison.json",
        "chunk_magnitude_calibration.json",
        "chunk_jacobian_construction.json",
    }
    missing = sorted(required - set(files))
    if missing:
        raise PreflightError(
            "archived checkpoints lack required stage contents: " + ", ".join(missing)
        )
    record = {
        "ok": True,
        "source": CALIBRATION_CHECKPOINT_DIR,
        "archive": ARCHIVED_CHECKPOINT_DIR,
        "n_files": len(files),
        "n_jacobian_chunks": n_jacobian,
        "n_carried_chunks": n_carried,
        "recomputation_required": False,
        "verified_against": RETRIEVED_FILE_HASHES_PATH,
        "sha256": files,
    }
    (dest / "archive_hashes.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return record
