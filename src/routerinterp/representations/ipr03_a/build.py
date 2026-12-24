"""Write IPR-03-A pilot implementation evidence. Does not launch paid work."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.acceptance import acceptance_matrix
from routerinterp.representations.ipr03_a.costs import (
    exploratory_cost_estimate,
    verify_runtime_and_reservations,
)
from routerinterp.representations.ipr03_a.design import (
    acceptance_and_go_nogo,
    exploratory_design,
)
from routerinterp.representations.ipr03_a.findings import production_findings_matrix
from routerinterp.representations.ipr03_a.launch_prep import launch_prep_findings_matrix
from routerinterp.representations.ipr03_a.packaging import (
    verify_isolated_replica,
    verify_remote_packaging,
)
from routerinterp.representations.ipr03_a.readout import readout_distinctness_report
from routerinterp.representations.ipr03_a.records import historical_record_corrections
from routerinterp.representations.ipr03_a.schema import raw_data_schema
from routerinterp.representations.ipr03_a.spec import EVIDENCE_DIRNAME, TASK_ID


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def run_ipr03_a_prep(*, root: Path | None = None) -> dict[str, Any]:
    return run_ipr03_a_implementation(root=root)


def run_ipr03_a_implementation(*, root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    evidence = base / "execution_records" / EVIDENCE_DIRNAME
    design = exploratory_design()
    packaging = verify_remote_packaging(base)
    replica = verify_isolated_replica(base)
    acceptance = acceptance_matrix()
    records = historical_record_corrections(base)
    schema = raw_data_schema()
    cost = exploratory_cost_estimate()
    runtime = verify_runtime_and_reservations()
    findings = production_findings_matrix()
    launch_prep = launch_prep_findings_matrix()
    readout = readout_distinctness_report(base)
    summary = {
        "ok": True,
        "task": TASK_ID,
        "baseline": design["baseline"],
        "paid_execution_authorized": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "ipr03_cleared": False,
        "positive_control_pathway_suspended": True,
        "implementation_complete_pending_audit": True,
        "scientific_execution": "failed_remote_packaging",
        "projected_usd": cost["projected_usd_total"],
        "sequential_peak_usd": cost["sequential_peak_usd"],
        "n_forward_equivalents": cost["n_forward_equivalents"],
        "proposed_function_timeout_seconds": cost["proposed_function_timeout_seconds"],
        "production_completion": True,
        "final_launch_preparation": True,
        "timeout_1800s_supported": runtime["timeout_1800s_supported"],
        "ensemble_size_per_family": design["controls"]["ensemble_size_per_family"],
        "n_prompts": design["sample"]["n_prompts"],
        "dose_l2": design["dose"]["dose_l2"],
        "stop": (
            "T013-T016 exploratory execution failed before scientific "
            "forwards. Paid execution is disabled. Stop for independent analysis."
        ),
    }
    _write(evidence / "design.json", design)
    _write(evidence / "sample.json", design["sample"])
    _write(evidence / "dose.json", design["dose"])
    _write(evidence / "cost_estimate.json", cost)
    _write(evidence / "runtime_verification.json", runtime)
    _write(evidence / "production_findings_matrix.json", findings)
    _write(evidence / "launch_prep_findings_matrix.json", launch_prep)
    _write(evidence / "packaging.json", packaging)
    _write(evidence / "replica.json", replica)
    _write(evidence / "acceptance.json", acceptance_and_go_nogo())
    _write(evidence / "c1_c6_acceptance_matrix.json", acceptance)
    _write(evidence / "raw_data_schema.json", schema)
    _write(evidence / "record_corrections.json", records)
    _write(evidence / "readout_distinctness.json", readout)
    _write(evidence / "summary.json", summary)
    return summary
