"""Execute R002 $0 generation, audit, and previous-campaign corrections."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r002.audit import audit_dataset
from routerinterp.representations.r002.budget import project_pilot_budget
from routerinterp.representations.r002.generate import generate_dataset, split_manifest
from routerinterp.representations.r002.hypotheses import (
    HYPOTHESES,
    PREDICTION_MATRIX,
    identifiability_assessment,
)
from routerinterp.representations.r002.spec import (
    IPR04_OUTPUT_SHA256,
    IPR04_SCRIPT_SHA256,
)
from routerinterp.representations.r002.t017_r1 import compute_t017_r1_corrections


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
        return
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_r002(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    report = base / "reviews/IPR-04.md"
    script = base / "reviews/ipr_04_evidence/ipr04_reanalysis.py"
    output = base / "reviews/ipr_04_evidence/ipr04_reanalysis_output.json"
    if _sha256(script) != IPR04_SCRIPT_SHA256:
        raise PreflightError("archived IPR-04 script hash differs from the supply")
    if _sha256(output) != IPR04_OUTPUT_SHA256:
        raise PreflightError("archived IPR-04 output hash differs from the supply")
    if not report.is_file():
        raise PreflightError("IPR-04 report is missing")
    section_a = report.read_text(encoding="utf-8").split(
        "## Section B — Research team (do not edit Section A)"
    )[0]
    if "FAIL — REMEDIATION REQUIRED" not in section_a:
        raise PreflightError("IPR-04 FAIL verdict is missing from Section A")
    if "The no-go decision is upheld" not in section_a:
        raise PreflightError("IPR-04 no-go finding is missing from Section A")
    if (
        hashlib.sha256(section_a.encode("utf-8")).hexdigest()
        != "57c88d0245630efe6d43ac1f273f6ee08ad6a639f75d407fac0f830e72b6c7a3"
    ):
        raise PreflightError("IPR-04 Section A hash differs from the archived report")

    dataset = generate_dataset()
    audit = audit_dataset(dataset)
    if not audit["ok"]:
        raise PreflightError("R002 dataset audit failed")
    ident = identifiability_assessment()
    if ident["stop_for_identifiability_failure"]:
        raise PreflightError("competing hypotheses are not identifiable")
    corrections = compute_t017_r1_corrections(base)
    budget = project_pilot_budget(audit)
    records = base / "execution_records/r002"
    _write(records / "dataset.json", dataset)
    _write(records / "split_manifest.json", split_manifest(dataset))
    _write(records / "audit.json", audit)
    _write(
        records / "hypotheses.json",
        {
            "hypotheses": HYPOTHESES,
            "prediction_matrix": PREDICTION_MATRIX,
            "identifiability": ident,
        },
    )
    _write(records / "budget.json", budget)
    t017_dir = base / "execution_records/t017_r1"
    _write(t017_dir / "corrections.json", corrections)
    hashes = {
        "dataset.json": _sha256(records / "dataset.json"),
        "split_manifest.json": _sha256(records / "split_manifest.json"),
        "audit.json": _sha256(records / "audit.json"),
        "hypotheses.json": _sha256(records / "hypotheses.json"),
        "budget.json": _sha256(records / "budget.json"),
        "t017_r1_corrections.json": _sha256(t017_dir / "corrections.json"),
        "ipr04_script": _sha256(script),
        "ipr04_output": _sha256(output),
    }
    _write(records / "hashes.json", hashes)
    _write(
        t017_dir / "hashes.json",
        {"corrections.json": hashes["t017_r1_corrections.json"]},
    )
    return {
        "ok": True,
        "identifiable": True,
        "n_items": dataset["n_items"],
        "audit_ok": audit["ok"],
        "t017_r1_matches_ipr04": corrections["matches_ipr04_reanalysis_within_1e-6"],
        "budget": budget,
        "hashes": hashes,
        "paid_execution": False,
        "model_forwards": 0,
        "sealed_test_accessed": False,
    }
