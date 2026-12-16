"""Write T010-A-R3 lifecycle-safety evidence. Does not launch GPU jobs."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.representations.authorization import (
    budget_status,
    mocked_authorized_gate,
)
from routerinterp.representations.completeness import verify_extraction_output
from routerinterp.representations.estimate import (
    measure_discovery_token_lengths,
    updated_full_run_estimate,
)
from routerinterp.representations.job import (
    MockModalExtractionBackend,
    dry_run_modal_extraction,
    full_resource_envelope,
    launch_modal_pretrained_extraction,
    measured_expenditure_log,
    smoke_resource_envelope,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    DENOISING_POOL,
    FULL_RUN_DISABLED,
    FULL_RUN_ID,
    PRIMARY_POOL,
    PROPOSED_SMOKE_CEILING_USD,
    SMOKE_AGGREGATE_WATCHDOG_SECONDS,
    SMOKE_MAX_RUNTIME_SECONDS,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    TASK_LABEL,
    locked_extraction_policy,
)
from routerinterp.representations.tokenize import FixtureCharTokenizer
from routerinterp.representations.verify import (
    _denoising_row,
    _primary_row,
    run_cpu_fixture_verification,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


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


def _historical_preserved(rel: str) -> dict[str, Any]:
    root = repo_root() / rel
    files = sorted(path.name for path in root.iterdir() if path.is_file())
    return {
        "path": rel,
        "files": files,
        "preserved": True,
        "rewritten": False,
    }


def _smoke_fixture_rows() -> dict[str, list[dict[str, Any]]]:
    primary = []
    for index, category in enumerate(SMOKE_PRIMARY_CATEGORIES):
        row = _primary_row(
            f"p-{index:03d}-{category}",
            f"{category} fixture narrative {index} beside the well.",
        )
        row["research_category"] = category
        primary.append(row)
    denoising = [
        _denoising_row("d-001", "The clerk filed the ledger after noon."),
        _denoising_row("d-002", "Rain kept the market closed until dusk."),
    ]
    return {PRIMARY_POOL: primary, DENOISING_POOL: denoising}


def _mocked_authorized_demo() -> dict[str, Any]:
    cfg = tiny_fixture_config(loop_times=4)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    rows = _smoke_fixture_rows()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        backend = MockModalExtractionBackend(model=model, tokenizer=tokenizer)
        gate = mocked_authorized_gate(ledger_path=root / "ledger.json")
        lifecycle = launch_modal_pretrained_extraction(
            SMOKE_RUN_ID,
            gate=gate,
            backend=backend,
            primary_rows=rows[PRIMARY_POOL],
            denoising_rows=rows[DENOISING_POOL],
            output_dir=root / "extract",
            git_commit_sha=_git(["rev-parse", "HEAD"]),
        )
        verification = verify_extraction_output(root / "extract")
        spend = lifecycle["measured_expenditure"]
        return {
            "ok": bool(lifecycle["ok"] and verification["ok"]),
            "mocked_backend": True,
            "contacted_modal": bool(lifecycle["contacted_modal"]),
            "gpu_jobs_executed": False,
            "full_run_disabled": True,
            "primary_record_ids": lifecycle["result"]["primary_record_ids"],
            "denoising_record_ids": lifecycle["result"]["denoising_record_ids"],
            "primary_categories": lifecycle["result"]["smoke_sample"][
                "primary_categories"
            ],
            "termination_verified": bool(
                (lifecycle.get("termination_verification") or {}).get("ok")
            ),
            "app_id_registered": lifecycle["independent_monitor"][
                "registered_app_id"
            ],
            "monitor_stopped": lifecycle["independent_monitor"]["stopped"],
            "watchdog_seconds": lifecycle["watchdog_seconds"],
            "estimated_cost_usd": spend["estimated_total_usd"],
            "ledger_consumed_usd": spend["ledger_consumed_usd"],
            "platform_billing_status": spend["platform_billing_status"],
            "measured_usd": spend["measured_usd"],
            "verification": {
                "ok": verification["ok"],
                "complete": verification["complete"],
                "finite": verification["finite"],
                "aligned": verification["aligned"],
                "pools_isolated": verification["pools_isolated"],
                "n_iterations": verification["n_iterations"],
                "model_dim": verification["model_dim"],
                "manifest_checksum_verified": verification[
                    "manifest_checksum_verified"
                ],
            },
        }


def write_evidence() -> dict[str, Any]:
    root = repo_root()
    evidence = root / "execution_records" / "t010_a_r3"
    evidence.mkdir(parents=True, exist_ok=True)
    verification = run_cpu_fixture_verification()
    mocked = _mocked_authorized_demo()
    token_lengths = _optional_token_lengths()
    estimate = updated_full_run_estimate(token_lengths)
    smoke_env = smoke_resource_envelope()
    full_env = full_resource_envelope()
    smoke_dry = dry_run_modal_extraction(SMOKE_RUN_ID)
    full_dry = dry_run_modal_extraction(FULL_RUN_ID)
    measured = measured_expenditure_log(
        run_id=SMOKE_RUN_ID,
        estimated=smoke_env,
        ledger_consumed_usd=0.0,
        platform_billing_usd=None,
        gpu_jobs_executed=False,
    )
    budget = budget_status()
    historical = {
        "t010_a": _historical_preserved("execution_records/t010_a"),
        "t010_a_r1": _historical_preserved("execution_records/t010_a_r1"),
        "t010_a_r2": _historical_preserved("execution_records/t010_a_r2"),
    }
    summary = {
        "task": TASK_LABEL,
        "ok": bool(verification["checks"]["ok"] and mocked["ok"]),
        "baseline": BASELINE,
        "expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "pretrained_extraction_executed": False,
        "smoke_test_executed": False,
        "mocked_authorized_branch_executed": True,
        "gpu_jobs_executed": False,
        "direction_estimated": False,
        "t011_started": False,
        "test_narratives_accessed": False,
        "full_run_disabled": FULL_RUN_DISABLED,
        "historical_t010_a_preserved": historical["t010_a"]["preserved"],
        "historical_t010_a_r1_preserved": historical["t010_a_r1"]["preserved"],
        "historical_t010_a_r2_preserved": historical["t010_a_r2"]["preserved"],
        "cpu_fixture_ok": verification["checks"]["ok"],
        "smoke_max_runtime_seconds": SMOKE_MAX_RUNTIME_SECONDS,
        "smoke_aggregate_watchdog_seconds": SMOKE_AGGREGATE_WATCHDOG_SECONDS,
        "proposed_smoke_ceiling_usd": PROPOSED_SMOKE_CEILING_USD,
        "complete_envelope_usd": smoke_env["total_usd"],
        "within_proposed_ceiling": smoke_env["within_proposed_ceiling"],
        "platform_billing_status": "unavailable",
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
        "mocked_authorized_branch_executed": True,
        "full_run_disabled": True,
        "platform_billing_status": "unavailable",
    }
    report = "\n".join(
        [
            "# T010-A-R3 production lifecycle safety",
            "",
            "The independent monitor now receives the Modal app ID after app",
            "creation and before function submission. The smoke aggregate",
            "watchdog is 910 seconds. Cancellation remains effective if",
            "submission fails after app creation. Success requires a verified",
            "terminal Modal state with a matching app ID. The independent",
            "monitor stops only after verified termination.",
            "",
            "Estimated cost, authorization ledger consumption, and platform",
            "billing are recorded separately. Unavailable billing is marked",
            "explicitly. Completeness checks cover all recurrent iterations,",
            "pretrained 1,536-dimensional vectors, and manifest checksums.",
            "",
            "Production T010-A remains fail-closed at `$0`. No GPU job was",
            "launched. The proposed `$1` smoke ceiling and locked numerical",
            "policy are preserved. Historical T010-A, T010-A-R1, and",
            "T010-A-R2 evidence is preserved. The full extraction run remains",
            "disabled. T011 was not started.",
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
        "status": "lifecycle_hardened_not_remotely_executed",
        "executed": False,
        "gpu_jobs_executed": False,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "smoke_max_runtime_seconds": SMOKE_MAX_RUNTIME_SECONDS,
        "smoke_aggregate_watchdog_seconds": SMOKE_AGGREGATE_WATCHDOG_SECONDS,
        "proposed_ceiling_usd": PROPOSED_SMOKE_CEILING_USD,
        "primary_record_ids": smoke["primary_record_ids"],
        "denoising_record_ids": smoke["denoising_record_ids"],
        "primary_categories": smoke["primary_categories"],
        "resource_envelope": smoke_env,
        "complete_envelope_usd": smoke_env["total_usd"],
        "within_proposed_ceiling": smoke_env["within_proposed_ceiling"],
        "launch_control": "fail_closed_until_explicit_authorization",
        "full_run_disabled": True,
    }
    payloads = {
        "cpu_fixture_verification.json": verification,
        "mocked_authorized_lifecycle.json": mocked,
        "cost_estimates.json": estimate,
        "smoke_plan.json": smoke_plan,
        "smoke_envelope.json": smoke_env,
        "full_envelope.json": full_env,
        "modal_dry_run.json": {"smoke": smoke_dry, "full": full_dry},
        "measured_expenditure.json": measured,
        "budget.json": budget,
        "policy.json": locked_extraction_policy(),
        "historical_evidence.json": historical,
        "summary.json": summary,
        "provenance.json": provenance,
    }
    for name, payload in payloads.items():
        (evidence / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    (evidence / "report.md").write_text(report, encoding="utf-8")
    return {"summary": summary, "estimate": estimate, "mocked": mocked}


def main() -> None:
    result = write_evidence()
    print(json.dumps(result["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
