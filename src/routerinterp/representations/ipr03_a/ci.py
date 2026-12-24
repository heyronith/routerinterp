"""Require green GitHub CI at the exact launch SHA."""

from __future__ import annotations

import json
import subprocess
from typing import Any

from routerinterp.execution.budget import PreflightError


def require_green_ci_at_sha(sha: str) -> dict[str, Any]:
    if len(sha) != 40:
        raise PreflightError("CI verification requires a 40-character git SHA")
    try:
        proc = subprocess.run(
            [
                "gh",
                "run",
                "list",
                "--commit",
                sha,
                "--workflow",
                "CI",
                "--limit",
                "5",
                "--json",
                "databaseId,url,conclusion,status,headSha",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PreflightError(f"CI verification failed to invoke gh: {exc}") from exc
    if proc.returncode != 0:
        raise PreflightError(
            f"gh run list failed: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    runs = json.loads(proc.stdout or "[]")
    success = [
        row
        for row in runs
        if str(row.get("headSha")) == sha and str(row.get("conclusion")) == "success"
    ]
    if not success:
        raise PreflightError(
            f"no successful GitHub CI run at exact SHA {sha}; refusing launch"
        )
    best = success[0]
    return {
        "ok": True,
        "sha": sha,
        "conclusion": "success",
        "run_id": best.get("databaseId"),
        "url": best.get("url"),
    }
