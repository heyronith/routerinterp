"""Dry-run preflight for T011-R2 protocol execution."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.budget import (
    require_zero_budget_or_authorized,
)
from routerinterp.representations.t011_r2.session_lifecycle import (
    build_session_launch_plans,
)
from routerinterp.representations.t011_r2.spec import (
    ACCEPTANCE_CRITERIA,
    AGGREGATION_RULES,
    BASELINE_COMMIT,
    DIRECTION_MODES,
    EXTRACTION_PINS,
    HARDWARE_PINS,
    PAIRWISE_COMPARES,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    TASK_ID,
)


def _git_head(repo_root: Path) -> str:
    out = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        text=True,
    ).strip()
    return out


def _git_clean(repo_root: Path) -> bool:
    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        text=True,
    )
    return status.strip() == ""


def run_dry_run_preflight(
    *,
    repo_root: Path,
    projected_usd: float = 0.0,
    require_clean_tree: bool = True,
) -> dict[str, Any]:
    """Validate pins, SHA cleanliness, budget, and session lifecycle plans.

    This is a dry-run only: it does not allocate GPU or start Modal jobs.
    """
    head = _git_head(repo_root)
    clean = _git_clean(repo_root)
    if require_clean_tree and not clean:
        raise PreflightError(
            f"execution requires a clean, committed working tree (HEAD={head})"
        )

    budget = require_zero_budget_or_authorized(projected_usd=projected_usd)
    plans = build_session_launch_plans()

    report = {
        "task_id": TASK_ID,
        "preflight_kind": "dry_run",
        "ok": True,
        "git": {
            "head": head,
            "clean": clean,
            "baseline_commit": BASELINE_COMMIT,
            "requires_clean_committed_execution_sha": True,
        },
        "budget": budget,
        "pilot": {
            "n_records": PILOT_N_RECORDS,
            "planning_ceiling_usd": PILOT_PLANNING_CEILING_USD,
            "sessions": [PROPOSED_SESSION_A, PROPOSED_SESSION_B],
        },
        "pins": {
            "extraction": EXTRACTION_PINS,
            "hardware": HARDWARE_PINS,
        },
        "science": {
            "acceptance_criteria": ACCEPTANCE_CRITERIA,
            "aggregation_rules": AGGREGATION_RULES,
            "pairwise_compares": list(PAIRWISE_COMPARES),
            "direction_modes": DIRECTION_MODES,
        },
        "session_launch_plans": {
            sid: {
                "session_id": p.session_id,
                "process_isolation": p.process_isolation,
                "model_initialization": p.model_initialization,
                "env": p.env,
                "pins": p.pins,
            }
            for sid, p in plans.items()
        },
        "restrictions": {
            "no_remote_execution": True,
            "no_gpu_allocation": True,
            "no_permutation_reruns": True,
            "no_sealed_test_access": True,
            "no_t012": True,
        },
    }
    return report


def write_preflight_report(path: Path, report: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return path
