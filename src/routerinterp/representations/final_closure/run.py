"""Write terminal closure records. Does not rewrite historical artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.final_closure.verify import (
    preserved_hashes,
    verify_ipr04_corrections,
    verify_r003_r1_design_failure,
)

ADJUDICATION_SHA256 = (
    "4b6399485bef0a5c1339c46ac69c561309b8ccb60c30fd65919ade5280171da9"
)


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_final_closure(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    adjudication = base / "reviews/IPR-R1-FINAL-ADJUDICATION.md"
    if _sha256(adjudication) != ADJUDICATION_SHA256:
        raise PreflightError("IPR-R1 final adjudication archive drifted")
    ipr04 = verify_ipr04_corrections(base)
    if not ipr04["f1_f4_verified"]:
        raise PreflightError(f"IPR-04 F1-F4 verification failed: {ipr04}")
    r003 = verify_r003_r1_design_failure(base)
    if not (
        r003["capability_degenerate"]
        and r003["held_out_control_duplicates"] == 12
        and r003["held_out_a_stance_only_pairs"] == 18
        and r003["functional_mapping_changes"] == 6
    ):
        raise PreflightError(f"R003-R1 design facts not confirmed: {r003}")
    hashes = preserved_hashes(base)
    records = base / "execution_records/final_closure"
    payload = {
        "task": "FINAL",
        "baseline": "24bb94d4aadf017c55f4f0658a3ffc5a8ef85311",
        "expenditure_usd": 0.0,
        "model_forwards": 0,
        "stop": True,
        "subsequent_research_tasks_disabled": True,
        "r003_r1_status": "design-stage non-identifiability",
        "ipr_r1_final_decision": "STOP",
        "affect_absence_claimed": False,
        "routing_feedback_absence_claimed": False,
        "publication_authorized": False,
        "further_redesign_authorized": False,
        "previous_campaign_settled_usd": 4.71774525,
        "previous_campaign_outstanding_reservations_usd": 0.0,
        "reformulation_expenditure_usd": 0.0,
        "reformulation_pilot_ceiling_usd": 10.0,
        "reformulation_pilot_spend_usd": 0.0,
        "campaign_outstanding_reservations_usd": 0.0,
        "project_ledger_unresolved_holds_usd": 1.39259563,
        "ipr04_verification": ipr04,
        "r003_r1_design_facts": r003,
        "preserved_hashes": hashes,
        "adjudication_sha256": ADJUDICATION_SHA256,
    }
    _write(records / "closure.json", payload)
    _write(
        records / "hashes.json",
        {"closure.json": _sha256(records / "closure.json"), **hashes},
    )
    return payload
