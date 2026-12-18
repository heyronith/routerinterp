"""Artifact-hash finalization with correct write ordering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.representations.t011_r1.checkpoints import sha256_file
from routerinterp.representations.t011_r1.execute import _write

HASH_MANIFEST_NAME = "artifact_hashes.json"


def write_artifact_hashes(evidence_dir: Path) -> dict[str, str]:
    """Hash all evidence files except the hash manifest; write manifest last.

    Correct order:
    1. Write scientific artifacts / reports / provenance JSON.
    2. Call this helper once.
    3. Do not rewrite hashed files afterward.
    """
    evidence_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for path in sorted(evidence_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name == HASH_MANIFEST_NAME:
            continue
        rel = path.relative_to(evidence_dir).as_posix()
        hashes[rel] = sha256_file(path)
    _write(evidence_dir / HASH_MANIFEST_NAME, hashes)
    return hashes


def bind_execution_provenance(
    *,
    git_commit_sha: str,
    working_tree: str,
    task: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "task": task,
        "git_commit_sha": git_commit_sha,
        "working_tree": working_tree,
        "artifact_hash_order": (
            "all_artifacts_written_before_artifact_hashes_json"
        ),
        "hash_manifest": HASH_MANIFEST_NAME,
    }
    if extra:
        payload.update(extra)
    return payload
