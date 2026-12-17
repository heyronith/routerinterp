"""T011-R1 expenditure reconciliation independent of scientific completion."""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

from routerinterp.representations.t011_r1.spec import (
    EVIDENCE_DIRNAME,
    MODAL_PLANNING_CEILING_USD,
    MODAL_RUN_ID,
    TASK_ID,
)


def load_closeout_spend(root: Path) -> dict[str, Any] | None:
    path = (
        root
        / "execution_records"
        / EVIDENCE_DIRNAME
        / "closeout"
        / "FAILURE_CLOSEOUT.json"
    )
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_modal_billing_today() -> dict[str, float]:
    proc = subprocess.run(
        [
            "modal",
            "billing",
            "report",
            "--for",
            "today",
            "--resolution",
            "h",
            "--show-resources",
            "--tz",
            "local",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = json.loads(proc.stdout)
    by: dict[str, float] = defaultdict(float)
    for row in rows:
        desc = str(row.get("description") or "")
        if "t011-r1" not in desc.lower() and "t011_r1" not in desc.lower():
            # Still attribute known routerinterp-t011-r1-cpu apps.
            if "routerinterp-t011-r1" not in desc.lower():
                continue
        by[str(row["object_id"])] += float(row["cost"])
    return {key: round(value, 6) for key, value in sorted(by.items())}


def reconcile_t011_r1_expenditure(
    root: Path,
    *,
    use_live_billing: bool = True,
) -> dict[str, Any]:
    """Sum all T011-R1 Modal attempts; do not double-count into safeguards."""
    by_app: dict[str, float] = {}
    source = "closeout"
    closeout = load_closeout_spend(root)
    billed = None
    if closeout is not None:
        billed = closeout.get("expenditure", {}).get(
            "actual_billing_by_app_usd_today"
        )
    if billed:
        by_app = {str(k): float(v) for k, v in billed.items()}
    if use_live_billing:
        try:
            live = fetch_modal_billing_today()
            if live:
                by_app = live
                source = "modal_billing_today"
        except Exception as exc:  # pragma: no cover - network/CLI
            source = f"closeout_fallback:{type(exc).__name__}"
    total = round(sum(by_app.values()), 6)
    remaining = round(MODAL_PLANNING_CEILING_USD - total, 6)
    return {
        "task_id": TASK_ID,
        "run_id": MODAL_RUN_ID,
        "planning_ceiling_usd": MODAL_PLANNING_CEILING_USD,
        "source": source,
        "by_app_usd": by_app,
        "cumulative_spent_usd": total,
        "remaining_headroom_usd": remaining,
        "scientific_completion_required_for_ledger": True,
        "double_count_into_phase_accrual": False,
        "note": (
            "Historical Modal billing is recorded once as already_spent_usd. "
            "Phase-aware safeguards accrue only the current run on top."
        ),
    }
