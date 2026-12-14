"""Assemble T005-S2-A preparation artifacts (local; $0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.campaign_monitor import diagnose_t005s1_monitor
from routerinterp.execution.workspace_verify import verify_workspace_readonly
from routerinterp.fidelity.frozen_expert import frozen_expert_arc_easy_protocol
from routerinterp.fidelity.hellaswag import hellaswag_native_protocol
from routerinterp.fidelity.l40s_plan import staged_l40s_fidelity_plan
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.throughput import throughput_benchmark_protocol
from routerinterp.fidelity.xllm_reference import independent_xllm_reference_path
from routerinterp.models.billing_reconciliation import billing_reconciliation


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_t005s1_artifact_hashes() -> dict[str, Any]:
    """Confirm historical T005-S1 evidence bytes still match ARTIFACT_HASHES."""
    root = repo_root() / "execution_records" / "t005s1"
    hash_path = root / "ARTIFACT_HASHES.json"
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
            mismatches.append(
                {"name": name, "recorded": digest, "actual": actual}
            )
    return {
        "ok": not mismatches and not missing,
        "n_recorded": len(recorded),
        "mismatches": mismatches,
        "missing": missing,
        "hash_manifest": str(hash_path),
    }


def build_s2a_preparation_report(*, billing_execute: bool = True) -> dict[str, Any]:
    """Build the full S2-A preparation report without paid execution."""
    hash_check = verify_t005s1_artifact_hashes()
    monitor = diagnose_t005s1_monitor()
    ref = independent_xllm_reference_path()
    billing_local = billing_reconciliation()
    workspace = verify_workspace_readonly(execute=billing_execute)
    report = {
        "task": "T005-S2-A",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "authorization_usd": 0,
        "baseline": "2e20fa81db1baecf45836947ac7014c607f39178",
        "ci": {
            "ruff_excludes_execution_records": True,
            "t005s1_artifact_hashes_preserved": hash_check,
        },
        "monitor_diagnosis": monitor,
        "hellaswag": hellaswag_native_protocol(),
        "frozen_expert_arc_easy": frozen_expert_arc_easy_protocol(),
        "independent_xllm_reference": ref,
        "throughput": throughput_benchmark_protocol(),
        "thresholds": fidelity_acceptance_thresholds(),
        "staged_l40s_plan": staged_l40s_fidelity_plan(),
        "billing_reconciliation_local": billing_local,
        "billing_workspace_readonly": workspace.as_dict(),
        "prohibitions": [
            "no_paid_execution",
            "no_new_checkpoint_download",
            "no_sealed_test_access",
            "no_T006",
        ],
        "ok": bool(hash_check.get("ok")) and bool(ref.get("ok")),
    }
    return report


def write_s2a_preparation_artifacts(
    *,
    out_dir: Path | None = None,
    billing_execute: bool = True,
) -> dict[str, Any]:
    """Write preparation JSON artifacts under execution_records/t005s2a/."""
    dest = out_dir or (repo_root() / "execution_records" / "t005s2a")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2a_preparation_report(billing_execute=billing_execute)
    (dest / "SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "monitor_diagnosis.json": report["monitor_diagnosis"],
        "hellaswag_protocol.json": report["hellaswag"],
        "frozen_expert_arc_easy.json": report["frozen_expert_arc_easy"],
        "xllm_reference_path.json": report["independent_xllm_reference"],
        "throughput_protocol.json": report["throughput"],
        "fidelity_thresholds.json": report["thresholds"],
        "staged_l40s_plan.json": report["staged_l40s_plan"],
        "billing_reconciliation_local.json": report["billing_reconciliation_local"],
        "billing_workspace_readonly.json": report["billing_workspace_readonly"],
        "t005s1_artifact_hash_check.json": report["ci"][
            "t005s1_artifact_hashes_preserved"
        ],
    }
    for name, payload in pieces.items():
        (dest / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(dest.iterdir())
        if p.is_file() and p.name != "ARTIFACT_HASHES.json"
    }
    (dest / "ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report["artifacts_dir"] = str(dest)
    report["artifact_count"] = len(hashes)
    return report
