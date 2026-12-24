"""Canonical invocation identities and committed provenance binding."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.provenance import local_git_state, require_verified_git_sha
from routerinterp.representations.ipr03_a.spec import (
    CAMPAIGN_ID,
    N_INVOCATIONS,
    N_PROMPTS,
    N_PROMPTS_PER_INVOCATION,
)


def _invocation_rows(*, recovery: bool) -> list[dict[str, Any]]:
    if N_PROMPTS != N_INVOCATIONS * N_PROMPTS_PER_INVOCATION:
        raise PreflightError("exploratory invocation plan does not cover 24 prompts")
    rows = []
    prefix = f"{CAMPAIGN_ID}-recovery-gpu_" if recovery else f"{CAMPAIGN_ID}-gpu_"
    for index in range(N_INVOCATIONS):
        rows.append(
            {
                "index": index,
                "invocation_id": f"{prefix}{index:04d}",
                "prompt_start": index * N_PROMPTS_PER_INVOCATION,
                "prompt_count": N_PROMPTS_PER_INVOCATION,
                "recovery": recovery,
            }
        )
    ids = [row["invocation_id"] for row in rows]
    if len(set(ids)) != N_INVOCATIONS:
        raise PreflightError("exploratory invocation identities are not unique")
    return rows


def canonical_invocations() -> list[dict[str, Any]]:
    return _invocation_rows(recovery=False)


def recovery_invocations() -> list[dict[str, Any]]:
    rows = _invocation_rows(recovery=True)
    original = {row["invocation_id"] for row in canonical_invocations()}
    if any(row["invocation_id"] in original for row in rows):
        raise PreflightError(
            "recovery invocation identities collide with the original campaign"
        )
    return rows


def require_canonical_invocation(payload: dict[str, Any]) -> dict[str, Any]:
    invocation_id = str(payload.get("invocation_id") or "")
    if not invocation_id:
        raise PreflightError("exploratory launch requires a canonical invocation_id")
    match = next(
        (
            row
            for row in (*canonical_invocations(), *recovery_invocations())
            if row["invocation_id"] == invocation_id
        ),
        None,
    )
    if match is None:
        raise PreflightError(
            "invocation_id is not one of the six sequential exploratory identities"
        )
    if "prompt_start" in payload and int(payload["prompt_start"]) != int(
        match["prompt_start"]
    ):
        raise PreflightError("prompt_start does not match the invocation identity")
    if "prompt_count" in payload and int(payload["prompt_count"]) != int(
        match["prompt_count"]
    ):
        raise PreflightError("prompt_count does not match the invocation identity")
    return match


def _tracked_tree_clean(repo: Path) -> bool:
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    return not dirty.strip()


def bind_committed_provenance(
    payload: dict[str, Any],
    *,
    repo: Path | None = None,
    require_clean: bool = True,
    require_fully_clean: bool = False,
) -> dict[str, Any]:
    """Bind HEAD to the payload SHA. Never invent a commit identifier."""
    root = Path(repo or repo_root())
    sha, tree = local_git_state(root)
    if sha == "pending" or len(sha) != 40:
        raise PreflightError("verified git commit SHA unavailable")
    supplied = str(payload.get("git_commit_sha") or "")
    if not supplied:
        raise PreflightError("launch payload requires git_commit_sha")
    if supplied != sha:
        raise PreflightError("payload git_commit_sha does not match verified HEAD")
    if require_fully_clean:
        verified, status = require_verified_git_sha(root, allow_dirty=False)
        if verified != sha:
            raise PreflightError("verified SHA drifted during provenance binding")
        tree = status
    elif require_clean and not _tracked_tree_clean(root):
        raise PreflightError(
            "tracked working tree is not clean; refusing provenance binding"
        )
    return {
        "ok": True,
        "git_commit_sha": sha,
        "working_tree_status": tree,
        "tracked_tree_clean": _tracked_tree_clean(root),
        "require_clean": require_clean,
        "require_fully_clean": require_fully_clean,
    }
