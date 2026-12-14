"""Assemble T005-S2-F independent numerical fidelity prepare artifacts ($0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.eval_plans import full_benchmark_evaluation_plans
from routerinterp.fidelity.monitored_launch import monitored_launch_protocol
from routerinterp.fidelity.numerical_compare import short_prompt_comparison
from routerinterp.fidelity.prepare_s2d import verify_t005s2c_artifact_hashes
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.upstream_scoring import verify_upstream_scoring
from routerinterp.models.numerical_estimate import (
    NUMERICAL_CEILING_USD,
    NUMERICAL_RUN_ID,
    NUMERICAL_TASK_ID,
    numerical_cost_plan,
    proposed_numerical_authorization_row,
)

BASELINE_SHA = "e2448339f6ff133eb002c5dc195386521d78fc6d"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s2e_artifact_hashes() -> dict[str, Any]:
    root = repo_root() / "execution_records" / "t005s2e"
    hash_path = root / "ARTIFACT_HASHES.json"
    if not hash_path.is_file():
        return {
            "ok": False,
            "missing_manifest": str(hash_path),
            "n_recorded": 0,
            "mismatches": [],
            "missing": [],
        }
    recorded = json.loads(hash_path.read_text(encoding="utf-8"))
    mismatches: list[dict[str, str]] = []
    missing: list[str] = []
    for name, digest in sorted(recorded.items()):
        path = root / name
        if not path.is_file():
            missing.append(name)
            continue
        actual = _sha256_file(path)
        if actual != digest:
            mismatches.append({"name": name, "recorded": digest, "actual": actual})
    return {
        "ok": not mismatches and not missing,
        "n_recorded": len(recorded),
        "mismatches": mismatches,
        "missing": missing,
        "hash_manifest": str(hash_path),
    }


def build_s2f_report() -> dict[str, Any]:
    auth = proposed_numerical_authorization_row()
    cost = numerical_cost_plan()
    thresholds = fidelity_acceptance_thresholds()
    numerical = short_prompt_comparison(seed=0, seq_len=4)
    upstream = verify_upstream_scoring(fetch_remote=True)
    plans = full_benchmark_evaluation_plans()
    monitor = monitored_launch_protocol()
    s2c = verify_t005s2c_artifact_hashes()
    s2e = verify_t005s2e_artifact_hashes()
    matches = [
        r
        for r in load_approvals()
        if r.task_id == NUMERICAL_TASK_ID and r.run_id == NUMERICAL_RUN_ID
    ]
    proposed_record = matches[0] if matches else None
    proposed_not_active = (
        proposed_record is not None and proposed_record.status == "proposed"
    )
    return {
        "task": "T005-S2-F",
        "phase": "prepare_launch_audit",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "baseline": BASELINE_SHA,
        "authorization_usd": NUMERICAL_CEILING_USD,
        "proposed_authorization": auth,
        "cost_plan": cost,
        "authorization_row_present": proposed_not_active,
        "authorization_activatable": (
            is_activatable(proposed_record) if proposed_record is not None else False
        ),
        "locked_thresholds": thresholds,
        "independent_forward_comparison": numerical,
        "upstream_scoring_verification": upstream,
        "full_benchmark_evaluation_plans": plans,
        "monitor_restoration": monitor,
        "ci": {
            "t005s2c_artifact_hashes_preserved": s2c,
            "t005s2e_artifact_hashes_preserved": s2e,
        },
        "prohibitions": [
            "no_full_benchmark_sweeps",
            "no_checkpoint_redownload",
            "no_T006",
            "no_paid_launch_before_independent_audit",
        ],
        "ok": bool(
            auth.get("status") == "proposed"
            and cost.get("within_ceiling")
            and numerical.get("ok")
            and upstream.get("ok")
            and plans.get("ok")
            and monitor.get("ok")
            and s2c.get("ok")
            and s2e.get("ok")
            and proposed_not_active
            and float(proposed_record.max_budget_usd) == NUMERICAL_CEILING_USD
        ),
    }


def write_s2f_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2f")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2f_report()
    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "proposed_authorization.json": report["proposed_authorization"],
        "cost_plan.json": report["cost_plan"],
        "locked_thresholds.json": report["locked_thresholds"],
        "independent_forward_comparison.json": report["independent_forward_comparison"],
        "upstream_scoring_verification.json": report["upstream_scoring_verification"],
        "full_benchmark_evaluation_plans.json": report[
            "full_benchmark_evaluation_plans"
        ],
        "monitor_restoration.json": report["monitor_restoration"],
        "t005s2c_artifact_hash_check.json": report["ci"][
            "t005s2c_artifact_hashes_preserved"
        ],
        "t005s2e_artifact_hash_check.json": report["ci"][
            "t005s2e_artifact_hashes_preserved"
        ],
    }
    written: dict[str, str] = {"SUMMARY.json": str(dest / "SUMMARY.json")}
    for name, payload in pieces.items():
        path = dest / name
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        written[name] = str(path)
    hashes = {
        name: _sha256_file(dest / name)
        for name in sorted(pieces)
        if (dest / name).is_file()
    }
    hashes["SUMMARY.json"] = _sha256_file(dest / "SUMMARY.json")
    (dest / "ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    written["ARTIFACT_HASHES.json"] = str(dest / "ARTIFACT_HASHES.json")
    return {
        "out_dir": str(dest),
        "artifact_count": len(written),
        "paths": written,
        "ok": report["ok"],
    }
