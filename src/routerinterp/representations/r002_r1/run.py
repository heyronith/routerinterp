"""Write R002-R1 corrected dataset artifacts. Does not overwrite rejected R002."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r002_r1.audit import audit_dataset
from routerinterp.representations.r002_r1.budget import project_pilot_budget
from routerinterp.representations.r002_r1.generate import (
    generate_dataset,
    split_manifest,
)
from routerinterp.representations.r002_r1.spec import REJECTED_DATASET_FILE_SHA256


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_r002_r1(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    rejected = base / "execution_records/r002/dataset.json"
    preserved = base / "execution_records/r002_rejected/dataset.json"
    if _sha256(rejected) != REJECTED_DATASET_FILE_SHA256:
        raise PreflightError("rejected R002 dataset was modified")
    if _sha256(preserved) != REJECTED_DATASET_FILE_SHA256:
        raise PreflightError("preserved rejected dataset copy was modified")
    dataset = generate_dataset()
    audit = audit_dataset(dataset)
    if not audit["ok"]:
        raise PreflightError(f"R002-R1 dataset audit failed: {audit}")
    budget = project_pilot_budget(audit)
    records = base / "execution_records/r002_r1"
    _write(records / "dataset.json", dataset)
    _write(records / "split_manifest.json", split_manifest(dataset))
    _write(records / "audit.json", audit)
    _write(records / "budget.json", budget)
    hashes = {
        "dataset.json": _sha256(records / "dataset.json"),
        "split_manifest.json": _sha256(records / "split_manifest.json"),
        "audit.json": _sha256(records / "audit.json"),
        "budget.json": _sha256(records / "budget.json"),
        "rejected_r002_dataset.json": _sha256(rejected),
    }
    _write(records / "hashes.json", hashes)
    return {
        "ok": True,
        "n_items": dataset["n_items"],
        "dataset_sha256": dataset["dataset_sha256"],
        "identifiable": not audit["identifiability"][
            "stop_for_identifiability_failure"
        ],
        "paid_execution": False,
        "model_forwards": 0,
        "hashes": hashes,
        "budget": budget,
    }
