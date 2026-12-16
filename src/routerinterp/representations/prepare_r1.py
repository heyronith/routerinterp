"""Write T010-A-R1 readiness evidence. Does not launch GPU jobs."""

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
from routerinterp.representations.job import (
    dry_run_modal_extraction,
    full_resource_envelope,
    measured_expenditure_log,
    smoke_resource_envelope,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    FULL_RUN_DISABLED,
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


def _historical_t010_a_preserved() -> dict[str, Any]:
    root = repo_root() / "execution_records" / "t010_a"
    files = sorted(path.name for path in root.iterdir() if path.is_file())
    return {
        "path": "execution_records/t010_a",
        "files": files,
        "preserved": True,
        "rewritten": False,
    }


def write_evidence() -> dict[str, Any]:
    root = repo_root()
    evidence = root / "execution_records" / "t010_a_r1"
    evidence.mkdir(parents=True, exist_ok=True)
    verification = run_cpu_fixture_verification()
    token_lengths = _optional_token_lengths()
    estimate = updated_full_run_estimate(token_lengths)
    smoke_env = smoke_resource_envelope()
    full_env = full_resource_envelope()
    smoke_dry = dry_run_modal_extraction(SMOKE_RUN_ID)
    full_dry = dry_run_modal_extraction(FULL_RUN_ID)
    measured = measured_expenditure_log(
        run_id=SMOKE_RUN_ID,
        estimated=smoke_env,
        measured_usd=0.0,
        gpu_jobs_executed=False,
    )
    budget = budget_status()
    historical = _historical_t010_a_preserved()
    summary = {
        "task": TASK_LABEL,
        "ok": bool(verification["checks"]["ok"]),
        "baseline": BASELINE,
        "expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "pretrained_extraction_executed": False,
        "smoke_test_executed": False,
        "gpu_jobs_executed": False,
        "direction_estimated": False,
        "t011_started": False,
        "test_narratives_accessed": False,
        "full_run_disabled": FULL_RUN_DISABLED,
        "historical_t010_a_preserved": historical["preserved"],
        "cpu_fixture_ok": verification["checks"]["ok"],
    }
    provenance = {
        "task_id": TASK_LABEL,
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
        "full_run_disabled": True,
    }
    report = "\n".join(
        [
            "# T010-A-R1 pretrained extraction readiness",
            "",
            "Checkpoint/resume identity is bound to model revision, checkpoint",
            "hash, tokenizer revision, dataset hash, extraction policy, and",
            "record text hashes. Artifact writes are atomic. Non-finite",
            "activations are rejected. Discovery partition and pool checks run",
            "at every extraction entry point. NRC VAD lexicon checksums are",
            "verified before use.",
            "",
            "The Modal pretrained extraction runner is implemented with",
            "fail-closed authorization, runtime limits, cancellation controls,",
            "and measured-expenditure logging. GPU jobs were not launched.",
            "The full extraction run remains disabled.",
            "",
            "Historical T010-A evidence is preserved. Sealed test narratives",
            "were not accessed. Representation directions were not estimated.",
            "T011 was not started.",
            "",
            f"Authorized expenditure: `${AUTHORIZED_EXPENDITURE_USD:.2f}`.",
            f"Baseline: `{BASELINE}`.",
            "",
            "Stop for independent audit.",
            "",
        ]
    )
    smoke = estimate["smoke"]
    smoke_plan = {
        "task": TASK_LABEL,
        "run_id": SMOKE_RUN_ID,
        "full_run_id": FULL_RUN_ID,
        "status": "prepared_not_executed",
        "executed": False,
        "gpu_jobs_executed": False,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "primary_record_ids": smoke["primary_record_ids"],
        "denoising_record_ids": smoke["denoising_record_ids"],
        "primary_categories": smoke["primary_categories"],
        "resource_envelope": smoke_env,
        "complete_envelope_usd": smoke_env["total_usd"],
        "launch_control": "fail_closed_until_explicit_authorization",
        "full_run_disabled": True,
    }
    payloads = {
        "cpu_fixture_verification.json": verification,
        "cost_estimates.json": estimate,
        "smoke_plan.json": smoke_plan,
        "smoke_envelope.json": smoke_env,
        "full_envelope.json": full_env,
        "modal_dry_run.json": {"smoke": smoke_dry, "full": full_dry},
        "measured_expenditure.json": measured,
        "budget.json": budget,
        "policy.json": locked_extraction_policy(),
        "historical_t010_a.json": historical,
        "summary.json": summary,
        "provenance.json": provenance,
    }
    for name, payload in payloads.items():
        (evidence / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    (evidence / "report.md").write_text(report, encoding="utf-8")
    return {"summary": summary, "estimate": estimate}


def main() -> None:
    result = write_evidence()
    print(json.dumps(result["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
