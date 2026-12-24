"""Write IPR-03-A preparation evidence. Does not launch paid work or T013."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.design import (
    acceptance_and_go_nogo,
    exploratory_design,
)
from routerinterp.representations.ipr03_a.packaging import verify_remote_packaging
from routerinterp.representations.ipr03_a.spec import EVIDENCE_DIRNAME, TASK_ID


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def run_ipr03_a_prep(*, root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    evidence = base / "execution_records" / EVIDENCE_DIRNAME
    design = exploratory_design()
    packaging = verify_remote_packaging(base)
    acceptance = acceptance_and_go_nogo()
    summary = {
        "ok": True,
        "task": TASK_ID,
        "baseline": design["baseline"],
        "paid_execution_authorized": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "ipr03_cleared": False,
        "positive_control_pathway_suspended": True,
        "proposed_amendment": True,
        "research_protocol_finalized": False,
        "projected_usd": design["cost"]["projected_usd_total"],
        "sequential_peak_usd": design["cost"]["sequential_peak_usd"],
        "ensemble_size_per_family": design["controls"]["ensemble_size_per_family"],
        "n_prompts": design["sample"]["n_prompts"],
        "dose_l2": design["dose"]["dose_l2"],
        "stop": (
            "IPR-03-A preparation complete. Stop for one consolidated "
            "independent scientific review. Do not implement or execute "
            "the paid pilot. Do not initiate T013."
        ),
    }
    _write(evidence / "design.json", design)
    _write(evidence / "sample.json", design["sample"])
    _write(evidence / "dose.json", design["dose"])
    _write(evidence / "cost_estimate.json", design["cost"])
    _write(evidence / "packaging.json", packaging)
    _write(evidence / "acceptance.json", acceptance)
    _write(evidence / "summary.json", summary)
    return summary
