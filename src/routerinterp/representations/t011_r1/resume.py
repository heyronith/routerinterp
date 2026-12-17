"""Resume provenance for T011-R1. Git SHA binding remains mandatory."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget_types import PreflightError
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011_r1.checkpoints import (
    sha256_file,
    verify_iteration_checkpoint,
)
from routerinterp.representations.t011_r1.spec import EVIDENCE_DIRNAME

ALLOWED_DIRTY_PREFIXES = (
    f"execution_records/{EVIDENCE_DIRNAME}/",
)


def porcelain_paths(repo: Path) -> list[str]:
    raw = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=repo,
        text=True,
    )
    paths: list[str] = []
    for line in raw.splitlines():
        if not line:
            continue
        entry = line[3:]
        if " -> " in entry:
            entry = entry.split(" -> ", 1)[1]
        paths.append(entry.strip())
    return paths


def unexpected_dirty_paths(paths: list[str]) -> list[str]:
    unexpected: list[str] = []
    for path in paths:
        if any(path.startswith(prefix) for prefix in ALLOWED_DIRTY_PREFIXES):
            continue
        unexpected.append(path)
    return unexpected


def require_resume_provenance(
    repo: Path | None = None,
    *,
    expected_sha: str | None = None,
) -> dict[str, Any]:
    """Bind resume to verified HEAD. Source edits still fail closed."""
    root = repo or repo_root()
    sha, tree = require_verified_git_sha(root, allow_dirty=True)
    if expected_sha and sha != expected_sha:
        raise PreflightError(
            f"resume SHA {sha} does not match expected execution SHA {expected_sha}"
        )
    dirty = porcelain_paths(root)
    unexpected = unexpected_dirty_paths(dirty)
    if unexpected:
        raise PreflightError(
            "resume refused: working tree has non-runtime changes: "
            + ", ".join(unexpected)
        )
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    checkpoints: dict[str, Any] = {}
    ckpt_root = evidence / "checkpoints"
    if ckpt_root.is_dir():
        for path in sorted(ckpt_root.glob("*/iteration_*.json")):
            checkpoints[path.relative_to(evidence).as_posix()] = (
                verify_iteration_checkpoint(path)
            )
    return {
        "git_commit_sha": sha,
        "working_tree": tree,
        "dirty_paths": dirty,
        "unexpected_dirty_paths": unexpected,
        "checkpoint_hashes": checkpoints,
        "source_integrity_required": True,
        "allow_dirty_source": False,
        "test_narratives_accessed": False,
    }


def snapshot_checkpoint_hashes(evidence: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    ckpt_root = evidence / "checkpoints"
    if not ckpt_root.is_dir():
        return hashes
    for path in sorted(ckpt_root.rglob("*")):
        if path.is_file():
            hashes[path.relative_to(evidence).as_posix()] = sha256_file(path)
    return hashes
