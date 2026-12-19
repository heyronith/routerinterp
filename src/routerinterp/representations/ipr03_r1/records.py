"""Scientific records remediation (F6/F7/F9) — supersession, audits, claims."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
from routerinterp.representations.t012.spec_d import (
    T012_B_ATTRIBUTABLE_USD,
    T012_B_CPU_USD,
    T012_B_GPU_USD,
)


def t012_claim_boundary_corrections() -> dict[str, Any]:
    """F6: correct overstated closeout labels."""
    return {
        "ok": True,
        "adjusted_observational_association": {
            "status": "not_evaluated",
            "reason": "computational_failure",
            "detail": (
                "Corrected T012-D analysis never ran: Modal calibration timed "
                "out before acceptance. Do not cite as 'inconclusive'."
            ),
        },
        "discriminant_pattern_distinctness": {
            "status": "not_evaluated",
            "reason": "uninformative_metric",
            "detail": (
                "T012 uncentered mean expert-mass cosine is ~0.99 by construction. "
                "Do not cite as 'failed' evidence of pattern non-distinctness."
            ),
        },
        "phase4_must_not_cite_either_label_as_evidence": True,
        "supersedes": (
            "execution_records/t012/scientific_closeout/research_lead_decision.json "
            "labels for association/discriminant only; historical file preserved"
        ),
    }


def qualitative_findings_archive() -> dict[str, Any]:
    """F7(iii): archive qualitative findings with attributable provenance."""
    return {
        "ok": True,
        "status": "archived_with_attributable_provenance",
        "source": "reviews/IPR-03.md Section A (external reviewer statement)",
        "invented": False,
        "findings": [
            {
                "id": "QF1",
                "text": (
                    "Reported-speech style in neutral items "
                    "(about 3.2 verbs per item)."
                ),
                "attribution": "IPR-03 external reviewer, finding F7",
            },
            {
                "id": "QF2",
                "text": "Stock phrases in synthetic stories.",
                "attribution": "IPR-03 external reviewer, finding F7",
            },
            {
                "id": "QF3",
                "text": "Reused character names across items.",
                "attribution": "IPR-03 external reviewer, finding F7",
            },
        ],
        "prior_stub_preserved": (
            "execution_records/t009_construct_amendment/qualitative_findings.json "
            "(status=not_located) is not overwritten"
        ),
        "also_see": "execution_records/semantic_label_audit/",
    }


def last_token_identity_plan() -> dict[str, Any]:
    """F7(i): plan for last-token × category tables + stratified contrasts."""
    return {
        "ok": True,
        "required": (
            "table of last-token identity × category for discovery "
            "and validation"
        ),
        "natural_contrasts": "stratified_or_matched_on_last_token_identity (AC3.4)",
        "length_sensitivity": "required for AC1.2 and natural contrasts (F7 ii)",
        "executable_on": "existing discovery activations + texts; no new extraction",
        "paid_execution_authorized": False,
        "status": "prepared",
    }


def research_lead_audit_dispositions() -> dict[str, Any]:
    """F9: genuine historical dispositions — never fabricate missing reviews."""
    return {
        "ok": True,
        "note": (
            "Dispositions below are research-lead archival statements for ROADMAP "
            "clarity. They are not substitute independent phase-review clearances."
        ),
        "fabricated_independent_reviews": False,
        "dispositions": [
            {
                "task": "T009 construct-selection amendment",
                "disposition": "research_lead_accepted_for_phase_progression",
                "independent_ipr": "covered_under_IPR-03_phase_scope_not_separate_gate",
                "evidence": "execution_records/t009_construct_amendment/",
            },
            {
                "task_family": "T010-A through T010-R8",
                "disposition": "research_lead_accepted_discovery_extraction_path",
                "independent_ipr": "inspected_at_IPR-03_commit_afc8170",
                "evidence": "execution_records/t010*/",
            },
            {
                "task_family": "T011 / T011-R1",
                "disposition": "research_lead_accepted_with_known_gaps",
                "gaps": [
                    "nine_contrasts_awaiting_corrected_computation",
                    "F9_lexical_specificity_not_met",
                ],
                "independent_ipr": "IPR-03_F1_F2",
                "evidence": "execution_records/t011/, execution_records/t011_r1/",
            },
            {
                "task": "T011-R2",
                "disposition": (
                    "scientific_closeout_PASS_representation_"
                    "reproducibility_only"
                ),
                "evidence": "execution_records/t011_r2/scientific_closeout/",
            },
            {
                "task": "T012",
                "disposition": "QUALIFIED_COMPLETE",
                "evidence": "execution_records/t012/scientific_closeout/",
            },
        ],
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }


def ensure_t012_b_ledger_entry() -> dict[str, Any]:
    """F9 / task: correct missing T012-B ledger consumption entry."""
    run_id = "T012-B-routing-extraction-pilot"
    target = ledger_path()
    with exclusive_ledger(target):
        ledger = Ledger.load(target)
        already = run_id in ledger.consumed
        if not already:
            ledger.consumed[run_id] = float(T012_B_ATTRIBUTABLE_USD)
            ledger.save(target)
        snapshot = {
            "reserved": dict(ledger.reserved),
            "consumed": dict(ledger.consumed),
            "reserved_usd": sum(ledger.reserved.values()),
            "consumed_usd": sum(ledger.consumed.values()),
        }
    return {
        "ok": True,
        "run_id": run_id,
        "amount_usd": T012_B_ATTRIBUTABLE_USD,
        "gpu_usd": T012_B_GPU_USD,
        "cpu_usd": T012_B_CPU_USD,
        "already_present": already,
        "written": not already,
        "ledger_snapshot": snapshot,
        "note": (
            "Attributable T012-B spend (excludes same-day T011-R2 billing rows). "
            "Historical measured_billing.json preserved."
        ),
    }


def write_records(out: Path) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    payloads = {
        "t012_claim_boundary_corrections.json": t012_claim_boundary_corrections(),
        "qualitative_findings_archive.json": qualitative_findings_archive(),
        "last_token_identity_plan.json": last_token_identity_plan(),
        "audit_dispositions.json": research_lead_audit_dispositions(),
        "t012_b_ledger_entry.json": ensure_t012_b_ledger_entry(),
    }
    for name, payload in payloads.items():
        (out / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    # Supersession notice (preserve historical closeout)
    notice = """# T012 scientific closeout — supersession notice (IPR-03-F6)

Historical documents under `execution_records/t012/scientific_closeout/` are
**preserved unchanged**.

Superseded labels (do not cite in Phase 4):

- Adjusted association: use **not evaluated (computational failure)**,
  not "inconclusive".
- Discriminant-pattern distinctness: use **not evaluated (uninformative metric)**,
  not "failed".

Authoritative correction: `t012_claim_boundary_corrections.json` in this directory.
"""
    (out / "t012_supersession_notice.md").write_text(notice, encoding="utf-8")

    # Also place qualitative archive under semantic_label_audit without wiping stub
    audit_dir = repo_root() / "execution_records" / "semantic_label_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    dest = audit_dir / "ipr03_qualitative_findings.json"
    dest.write_text(
        json.dumps(
            payloads["qualitative_findings_archive.json"],
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    wrote = list(payloads) + ["t012_supersession_notice.md", str(dest)]
    return {"ok": True, "wrote": wrote}
