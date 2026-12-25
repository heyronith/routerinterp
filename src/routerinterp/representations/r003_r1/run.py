"""Write R003-R1 artifacts. Does not overwrite rejected datasets."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r003_r1.audit import (
    audit_dataset,
    audit_rejected_r003,
)
from routerinterp.representations.r003_r1.budget import project_r004_workload
from routerinterp.representations.r003_r1.generate import (
    generate_dataset,
    split_manifest,
)
from routerinterp.representations.r003_r1.protocol import locked_protocol
from routerinterp.representations.r003_r1.spec import (
    R002_R1_DATASET_FILE_SHA256,
    R003_DATASET_FILE_SHA256,
    REJECTED_R002_DATASET_FILE_SHA256,
)
from routerinterp.representations.r003_r1.tokenizer_audit import audit_tokenizer


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _preserve_rejected_r003(base: Path) -> None:
    source = base / "execution_records/r003"
    target = base / "execution_records/r003_rejected"
    if _sha256(source / "dataset.json") != R003_DATASET_FILE_SHA256:
        raise PreflightError("rejected R003 dataset was modified")
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        dest = target / path.name
        if not dest.exists():
            shutil.copy2(path, dest)
        if path.is_file() and _sha256(path) != _sha256(dest):
            raise PreflightError(f"rejected R003 copy drifted: {path.name}")


def run_r003_r1(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    if _sha256(base / "execution_records/r002/dataset.json") != (
        REJECTED_R002_DATASET_FILE_SHA256
    ):
        raise PreflightError("rejected R002 dataset was modified")
    if _sha256(base / "execution_records/r002_r1/dataset.json") != (
        R002_R1_DATASET_FILE_SHA256
    ):
        raise PreflightError("R002-R1 dataset was modified")
    _preserve_rejected_r003(base)
    rejected = json.loads(
        (base / "execution_records/r003/dataset.json").read_text(encoding="utf-8")
    )
    rejected_audit = audit_rejected_r003(rejected)
    if rejected_audit["ok"] or not rejected_audit["fails_corrected_audit"]:
        raise PreflightError("rejected R003 dataset did not fail the new audit")
    dataset = generate_dataset()
    audit = audit_dataset(dataset)
    if not audit["ok"]:
        raise PreflightError(f"R003-R1 audit failed: {audit}")
    if audit["identifiability"]["stop_for_construct_nonidentifiability"]:
        raise PreflightError("R003-R1 stopped for construct non-identifiability")
    tokenizer = audit_tokenizer(dataset)
    if not tokenizer["ok"]:
        raise PreflightError(f"R003-R1 tokenizer audit failed: {tokenizer}")
    protocol = locked_protocol()
    budget = project_r004_workload(dataset)
    if not budget["fits_r004_allocation"]:
        raise PreflightError("R004 workload exceeds the $2 allocation")
    records = base / "execution_records/r003_r1"
    _write(records / "dataset.json", dataset)
    _write(records / "split_manifest.json", split_manifest(dataset))
    _write(records / "audit.json", audit)
    _write(records / "rejected_r003_audit.json", rejected_audit)
    _write(records / "tokenizer_audit.json", tokenizer)
    _write(records / "protocol.json", protocol)
    _write(records / "r004_workload.json", budget)
    hashes = {
        name: _sha256(records / name)
        for name in (
            "dataset.json",
            "split_manifest.json",
            "audit.json",
            "rejected_r003_audit.json",
            "tokenizer_audit.json",
            "protocol.json",
            "r004_workload.json",
        )
    }
    hashes["rejected_r003_dataset.json"] = _sha256(
        base / "execution_records/r003/dataset.json"
    )
    _write(records / "hashes.json", hashes)
    return {
        "ok": True,
        "n_items": dataset["n_items"],
        "dataset_sha256": dataset["dataset_sha256"],
        "stop": False,
        "model_forwards": 0,
        "hashes": hashes,
        "budget": budget,
    }
