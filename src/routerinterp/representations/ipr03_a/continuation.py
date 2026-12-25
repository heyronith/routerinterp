"""Preserve completed recovery evidence and prepare remaining invocations."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.identity import recovery_invocations
from routerinterp.representations.ipr03_a.spec import (
    AUTHORIZED_CEILING_USD,
    CAMPAIGN_ID,
    CONTINUATION_LEDGER_DIR,
    HISTORICAL_INCOMPLETE_RECOVERY_DIR,
    ORIGINAL_PRODUCTION_DIR,
    RECOVERY_OUTPUT_DIR,
)

ORIGINAL_FAIL_USD = 0.051539
RECOVERY_0000_USD = 0.71398413
INCOMPLETE_COMMITTED_USD = 0.76552313
ACCIDENTAL_TEST_LAUNCH_USD = 0.00142412
ORIGINAL_FAIL_INVOCATION = "IPR-03-A-exploratory-pilot-gpu_0000"
RECOVERY_0000_INVOCATION = "IPR-03-A-exploratory-pilot-recovery-gpu_0000"
ACCIDENTAL_TEST_LAUNCH_ID = "IPR-03-A-exploratory-pilot-accidental-test-launch"
HISTORICAL_CAMPAIGN_FILES = (
    "CLOSEOUT.md",
    "classification.json",
    "closeout.json",
    "launch_intent.json",
    "progress.json",
    "project_ledger_snapshot.json",
    "scientific_artifact_hashes.json",
    "stage_ledger.json",
    "supervisor_failure.json",
    "supervisor_identity.json",
)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preserve_historical_failures(root: Path | None = None) -> dict[str, Any]:
    """Keep original and incomplete-recovery closeouts before continuation writes."""
    base = Path(root or repo_root())
    production = base / ORIGINAL_PRODUCTION_DIR
    recovery = base / RECOVERY_OUTPUT_DIR
    historical = base / HISTORICAL_INCOMPLETE_RECOVERY_DIR
    original_closeout = json.loads(
        (production / "closeout.json").read_text(encoding="utf-8")
    )
    original_ledger = json.loads(
        (production / "stage_ledger.json").read_text(encoding="utf-8")
    )
    if original_closeout.get("outcome") != "FAIL":
        raise PreflightError("original campaign closeout is not the preserved FAIL")
    if abs(float(original_closeout["measured_usd"]) - ORIGINAL_FAIL_USD) > 1e-12:
        raise PreflightError("original FAIL expenditure was modified")
    original_row = original_ledger["campaigns"][CAMPAIGN_ID]["invocations"][
        ORIGINAL_FAIL_INVOCATION
    ]
    if abs(float(original_row["settled_usd"]) - ORIGINAL_FAIL_USD) > 1e-12:
        raise PreflightError("tracked production ledger was modified")
    historical.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in HISTORICAL_CAMPAIGN_FILES:
        source = recovery / name
        dest = historical / name
        if source.is_file() and not dest.is_file():
            shutil.copy2(source, dest)
        if dest.is_file():
            copied.append(name)
    incomplete = json.loads((historical / "closeout.json").read_text(encoding="utf-8"))
    if incomplete.get("outcome") != "FAIL":
        raise PreflightError("incomplete recovery closeout was not preserved")
    incomplete_usd = float(incomplete["cumulative_measured_usd"])
    if abs(incomplete_usd - INCOMPLETE_COMMITTED_USD) > 1e-12:
        raise PreflightError("incomplete recovery expenditure was modified")
    return {
        "ok": True,
        "original_fail_preserved": True,
        "incomplete_recovery_preserved": True,
        "historical_dir": str(historical),
        "copied": copied,
        "original_measured_usd": ORIGINAL_FAIL_USD,
        "incomplete_cumulative_usd": INCOMPLETE_COMMITTED_USD,
    }


def authenticate_recovery_0000(root: Path | None = None) -> dict[str, Any]:
    """Verify invocation 0000 artifacts against the archived hashes."""
    base = Path(root or repo_root())
    recovery = base / RECOVERY_OUTPUT_DIR
    hash_path = recovery / "scientific_artifact_hashes.json"
    historical_hashes = (
        base / HISTORICAL_INCOMPLETE_RECOVERY_DIR / "scientific_artifact_hashes.json"
    )
    if not hash_path.is_file() and historical_hashes.is_file():
        hash_path = historical_hashes
    recorded = json.loads(hash_path.read_text(encoding="utf-8"))
    retrieved = (
        recovery
        / RECOVERY_0000_INVOCATION
        / "retrieved"
        / RECOVERY_0000_INVOCATION
    )
    verified = []
    for relative, meta in recorded.items():
        path = retrieved / relative
        if not path.is_file():
            raise PreflightError(f"missing archived recovery artifact: {relative}")
        digest = _sha256(path)
        size = path.stat().st_size
        if digest != meta["sha256"] or size != int(meta["bytes"]):
            raise PreflightError(f"recovery artifact hash mismatch: {relative}")
        verified.append(relative)
    result = json.loads((retrieved / "result.json").read_text(encoding="utf-8"))
    raw = json.loads((retrieved / "raw_measurements.json").read_text(encoding="utf-8"))
    n_prompts = int(raw.get("n_prompts") or result.get("n_prompts") or 0)
    n_forwards = int(result.get("n_forwards") or 0)
    if n_prompts != 4 or n_forwards != 616:
        raise PreflightError("recovery invocation 0000 is not the completed 4/616 run")
    if result.get("ok") is not True:
        raise PreflightError("recovery invocation 0000 scientific result is not ok")
    if result.get("sealed_test_accessed") or result.get("t013_started"):
        raise PreflightError(
            "recovery invocation 0000 violated sealed-test or T013 locks"
        )
    return {
        "ok": True,
        "invocation_id": RECOVERY_0000_INVOCATION,
        "n_verified_files": len(verified),
        "n_prompts": n_prompts,
        "n_forwards": n_forwards,
        "git_commit_sha": result.get("git_commit_sha"),
        "hashes_match": True,
    }


def record_descriptive_interim_analysis(root: Path | None = None) -> dict[str, Any]:
    """Record that descriptive interim analysis preceded continuation."""
    base = Path(root or repo_root())
    auth = authenticate_recovery_0000(base)
    retrieved = (
        base
        / RECOVERY_OUTPUT_DIR
        / RECOVERY_0000_INVOCATION
        / "retrieved"
        / RECOVERY_0000_INVOCATION
    )
    raw = json.loads((retrieved / "raw_measurements.json").read_text(encoding="utf-8"))
    prompts = list(raw.get("prompts") or [])
    topics = [str(row.get("topic")) for row in prompts]
    descriptive_rows = []
    for row in prompts:
        packs = list(row.get("packs") or [])
        treat_plus = next(
            pack
            for pack in packs
            if pack.get("is_treatment") and float(pack.get("sign")) == 1.0
        )
        descriptive_rows.append(
            {
                "record_id": row.get("record_id"),
                "topic": row.get("topic"),
                "n_forwards": row.get("n_forwards"),
                "n_packs": len(packs),
                "treatment_tvd_B": float(treat_plus["tvd_vs_A"]["B"]),
                "treatment_readout_B_minus_C": (
                    float(treat_plus["readout"]["B"])
                    - float(treat_plus["readout"]["C"])
                ),
            }
        )
    payload = {
        "ok": True,
        "descriptive_interim_analysis_occurred": True,
        "before_campaign_continuation": True,
        "registered_h1_h2_h3_computed": False,
        "n_prompts_available": len(prompts),
        "n_prompts_registered": 24,
        "n_topics_available": len(set(topics)),
        "n_topics_registered": 12,
        "n_forwards_completed": sum(int(row.get("n_forwards") or 0) for row in prompts),
        "design_modified_from_interim_findings": False,
        "scientific_parameters_unchanged": True,
        "authenticated_0000": auth,
        "prompt_level_descriptive_rows": descriptive_rows,
        "notes": [
            "Descriptive interim analysis used only the four completed prompts.",
            "Registered H1-H3 estimands require all 24 prompts across 12 topics.",
            "Campaign continuation does not modify the registered scientific design.",
        ],
    }
    dest = base / RECOVERY_OUTPUT_DIR / "interim_analysis.json"
    _write(dest, payload)
    markdown = "\n".join(
        [
            "# Descriptive interim analysis before campaign continuation",
            "",
            "Descriptive interim analysis of recovery invocation 0000 occurred",
            "before continuation. The registered scientific design was not modified.",
            "",
            f"Completed prompts: {payload['n_prompts_available']} / 24.",
            f"Completed forwards: {payload['n_forwards_completed']} / 3696.",
            f"Topics present: {payload['n_topics_available']} / 12.",
            "",
            "Registered H1, H2 and H3 estimands were not computed on this",
            "incomplete sample. Prompt-level descriptive rows are archived in",
            "`interim_analysis.json`.",
            "",
        ]
    )
    (base / RECOVERY_OUTPUT_DIR / "INTERIM_ANALYSIS.md").write_text(
        markdown, encoding="utf-8"
    )
    return payload


def prepare_continuation_stage_ledger(root: Path | None = None) -> Path:
    """Copy the preserved recovery ledger into an untracked continuation ledger."""
    base = Path(root or repo_root())
    historical = base / HISTORICAL_INCOMPLETE_RECOVERY_DIR / "stage_ledger.json"
    tracked_recovery = base / RECOVERY_OUTPUT_DIR / "stage_ledger.json"
    source = historical if historical.is_file() else tracked_recovery
    runtime = base / CONTINUATION_LEDGER_DIR / "stage_ledger.json"
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if not runtime.is_file():
        runtime.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    ledger = json.loads(runtime.read_text(encoding="utf-8"))
    original = ledger["campaigns"][CAMPAIGN_ID]["invocations"][ORIGINAL_FAIL_INVOCATION]
    recovery = ledger["campaigns"][CAMPAIGN_ID]["invocations"][RECOVERY_0000_INVOCATION]
    if original.get("status") != "settled" or abs(
        float(original["settled_usd"]) - ORIGINAL_FAIL_USD
    ) > 1e-12:
        raise PreflightError(
            "continuation ledger does not preserve original FAIL spend"
        )
    if recovery.get("status") != "settled" or abs(
        float(recovery["settled_usd"]) - RECOVERY_0000_USD
    ) > 1e-12:
        raise PreflightError(
            "continuation ledger does not preserve recovery 0000 spend"
        )
    _record_accidental_test_launch_spend(ledger, base / RECOVERY_OUTPUT_DIR)
    ledger["ceiling_usd"] = float(AUTHORIZED_CEILING_USD)
    runtime.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    production = json.loads(
        (base / ORIGINAL_PRODUCTION_DIR / "stage_ledger.json").read_text(
            encoding="utf-8"
        )
    )
    if abs(float(production["committed_usd"]) - ORIGINAL_FAIL_USD) > 1e-12:
        raise PreflightError("tracked production ledger was modified")
    return runtime


def completed_recovery_invocation(
    dest: Path, invocation_id: str
) -> dict[str, Any] | None:
    state_path = Path(dest) / invocation_id / "campaign_state.json"
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("status") == "complete" and "measured_usd" in state:
        return state
    return None


def remaining_recovery_invocations() -> list[dict[str, Any]]:
    return [row for row in recovery_invocations() if row["index"] > 0]


def _record_accidental_test_launch_spend(
    ledger: dict[str, Any], recovery_dir: Path
) -> None:
    """Count the settled accidental test-launch spend against the campaign ceiling."""
    evidence = Path(recovery_dir) / "accidental_test_launch" / "billing_settlement.json"
    if not evidence.is_file():
        return
    settled = json.loads(evidence.read_text(encoding="utf-8"))
    amount = float(settled["settled_measured_usd"])
    settled_ok = settled.get("settled") is True
    if abs(amount - ACCIDENTAL_TEST_LAUNCH_USD) > 1e-12 or not settled_ok:
        raise PreflightError(
            "accidental test-launch expenditure is not the settled amount"
        )
    if settled.get("scientific_invocation") is not False:
        raise PreflightError(
            "accidental test launch must remain a non-scientific spend"
        )
    campaign = ledger["campaigns"].setdefault(CAMPAIGN_ID, {"invocations": {}})
    campaign["invocations"][ACCIDENTAL_TEST_LAUNCH_ID] = {
        "reserved_usd": amount,
        "settled_usd": amount,
        "status": "settled",
        "scientific_invocation": False,
    }
    committed = 0.0
    outstanding = 0.0
    for camp in ledger["campaigns"].values():
        for row in camp["invocations"].values():
            committed += float(
                row["settled_usd"]
                if row.get("settled_usd") is not None
                else row["reserved_usd"]
            )
            if row.get("settled_usd") is None:
                outstanding += float(row["reserved_usd"])
    ledger["committed_usd"] = committed
    ledger["outstanding_reserved_usd"] = outstanding
