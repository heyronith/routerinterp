"""Write R003 lock artifacts. Does not overwrite previous datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r003.audit import audit_dataset
from routerinterp.representations.r003.budget import project_r004_workload
from routerinterp.representations.r003.generate import (
    generate_r003_dataset,
    split_manifest,
)
from routerinterp.representations.r003.protocol import locked_protocol
from routerinterp.representations.r003.spec import (
    R002_R1_DATASET_FILE_SHA256,
    REJECTED_R002_DATASET_FILE_SHA256,
)
from routerinterp.representations.r003.tokenizer_audit import audit_tokenizer


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_r003(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    rejected = base / "execution_records/r002/dataset.json"
    preserved = base / "execution_records/r002_rejected/dataset.json"
    r1 = base / "execution_records/r002_r1/dataset.json"
    if _sha256(rejected) != REJECTED_R002_DATASET_FILE_SHA256:
        raise PreflightError("rejected R002 dataset was modified")
    if _sha256(preserved) != REJECTED_R002_DATASET_FILE_SHA256:
        raise PreflightError("preserved rejected dataset copy was modified")
    if _sha256(r1) != R002_R1_DATASET_FILE_SHA256:
        raise PreflightError("R002-R1 dataset was modified")
    dataset = generate_r003_dataset()
    audit = audit_dataset(dataset)
    if not audit["ok"]:
        raise PreflightError(f"R003 dataset audit failed: {audit}")
    tokenizer = audit_tokenizer(dataset)
    if not tokenizer["ok"]:
        raise PreflightError(f"R003 tokenizer audit failed: {tokenizer}")
    protocol = locked_protocol()
    budget = project_r004_workload(dataset)
    if not budget["fits_r004_allocation"]:
        raise PreflightError("R004 workload exceeds the $2 allocation")
    expected = budget["expected_counts"]
    if budget["forwards"]["total"] != expected["total_forwards"]:
        raise PreflightError("R004 forward counts do not match the lock")
    records = base / "execution_records/r003"
    _write(records / "dataset.json", dataset)
    _write(records / "split_manifest.json", split_manifest(dataset))
    _write(records / "audit.json", audit)
    _write(records / "tokenizer_audit.json", tokenizer)
    _write(records / "protocol.json", protocol)
    _write(records / "r004_workload.json", budget)
    hashes = {
        "dataset.json": _sha256(records / "dataset.json"),
        "split_manifest.json": _sha256(records / "split_manifest.json"),
        "audit.json": _sha256(records / "audit.json"),
        "tokenizer_audit.json": _sha256(records / "tokenizer_audit.json"),
        "protocol.json": _sha256(records / "protocol.json"),
        "r004_workload.json": _sha256(records / "r004_workload.json"),
        "rejected_r002_dataset.json": _sha256(rejected),
        "r002_r1_dataset.json": _sha256(r1),
    }
    _write(records / "hashes.json", hashes)
    return {
        "ok": True,
        "n_items": dataset["n_items"],
        "dataset_sha256": dataset["dataset_sha256"],
        "n_unique_capture_prefixes": audit["prefix_audit"][
            "n_unique_capture_prefixes"
        ],
        "identifiable_distinction": not audit["identifiability"][
            "stop_for_construct_nonidentifiability"
        ],
        "paid_execution": False,
        "model_forwards": 0,
        "hashes": hashes,
        "r004_workload": budget,
    }
