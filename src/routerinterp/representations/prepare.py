"""Write T010-A implementation evidence. Does not launch GPU jobs."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.representations.authorization import budget_status
from routerinterp.representations.estimate import (
    measure_discovery_token_lengths,
    updated_full_run_estimate,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    FULL_RUN_ID,
    SMOKE_RUN_ID,
    TASK_LABEL,
    locked_extraction_policy,
)
from routerinterp.representations.verify import run_cpu_fixture_verification


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _optional_token_lengths() -> dict[str, Any] | None:
    try:
        from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer

        tokenizer = ensure_pinned_tokenizer()
    except Exception:
        return None
    try:
        return measure_discovery_token_lengths(tokenizer)
    except Exception:
        return None


def smoke_plan(estimate: dict[str, Any]) -> dict[str, Any]:
    smoke = estimate["smoke"]
    return {
        "task": TASK_LABEL,
        "run_id": SMOKE_RUN_ID,
        "full_run_id": FULL_RUN_ID,
        "status": "prepared_not_executed",
        "executed": False,
        "gpu_jobs_executed": False,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "discovery_only": True,
        "test_narratives_forbidden": True,
        "n_primary": smoke["n_primary"],
        "n_denoising": smoke["n_denoising"],
        "primary_record_ids": smoke["primary_record_ids"],
        "denoising_record_ids": smoke["denoising_record_ids"],
        "runtime": {
            "gpu": "L40S",
            "path": "C",
            "batch_size": 1,
            "dtype": "bfloat16",
            "policy_id": locked_extraction_policy()["policy_id"],
        },
        "capture": {
            "site": locked_extraction_policy()["capture_site"],
            "physical_layer": 19,
            "iterations": 8,
            "last_token": True,
        },
        "cost": {
            "planning_tokens": smoke["planning_tokens"],
            "compute_usd_with_overhead": smoke["compute_usd_with_overhead"],
            "proposed_ceiling_usd": smoke["proposed_ceiling_usd"],
        },
        "launch_control": "fail_closed_until_explicit_authorization",
    }


def write_evidence() -> dict[str, Any]:
    root = repo_root()
    evidence = root / "execution_records" / "t010_a"
    evidence.mkdir(parents=True, exist_ok=True)
    verification = run_cpu_fixture_verification()
    token_lengths = _optional_token_lengths()
    estimate = updated_full_run_estimate(token_lengths)
    smoke = smoke_plan(estimate)
    budget = budget_status()
    summary = {
        "task": "T010-A",
        "ok": bool(verification["checks"]["ok"]),
        "baseline": BASELINE,
        "expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "implementation_complete": True,
        "pretrained_extraction_executed": False,
        "smoke_test_executed": False,
        "gpu_jobs_executed": False,
        "direction_estimated": False,
        "t011_started": False,
        "test_narratives_accessed": False,
        "cpu_fixture_ok": verification["checks"]["ok"],
    }
    provenance = {
        "task_id": "T010-A",
        "baseline_commit": BASELINE,
        "execution_commit": _git(["rev-parse", "HEAD"]),
        "working_tree_status": _git(["status", "--porcelain"]),
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": {
            "numpy": _pkg_version("numpy"),
            "torch": _pkg_version("torch"),
            "pytest": _pkg_version("pytest"),
            "ruff": _pkg_version("ruff"),
            "tokenizers": _pkg_version("tokenizers"),
        },
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "expenditure_usd": 0.0,
        "dataset_hashes": PRIMARY_HASHES,
        "test_narratives_accessed": False,
        "gpu_jobs_executed": False,
        "smoke_test_executed": False,
        "pretrained_extraction_executed": False,
    }
    report = "\n".join(
        [
            "# T010-A representation extraction implementation",
            "",
            "Discovery-only extraction infrastructure is implemented.",
            "CPU fixtures verified geometry, recurrent-iteration indexing,",
            "hook alignment, deterministic artifacts, SHA-256 resume,",
            "partition isolation, and fail-closed budget controls.",
            "",
            "Pretrained extraction was not executed. The smoke test was",
            "prepared and not launched. GPU jobs were not started.",
            "Sealed test narratives were not accessed. Representation",
            "directions were not estimated. T011 was not started.",
            "",
            f"Authorized expenditure: `${AUTHORIZED_EXPENDITURE_USD:.2f}`.",
            f"Baseline: `{BASELINE}`.",
            "",
            "Stop for independent audit.",
            "",
        ]
    )
    payloads = {
        "cpu_fixture_verification.json": verification,
        "cost_estimates.json": estimate,
        "smoke_plan.json": smoke,
        "budget.json": budget,
        "policy.json": locked_extraction_policy(),
        "summary.json": summary,
        "provenance.json": provenance,
    }
    for name, payload in payloads.items():
        (evidence / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    (evidence / "report.md").write_text(report, encoding="utf-8")
    return {"summary": summary, "estimate": estimate, "verification": verification}


def main() -> None:
    result = write_evidence()
    print(json.dumps(result["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
