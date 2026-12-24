"""Remote dependency checklist and isolated replica verification."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.sampling import select_exploratory_sample
from routerinterp.representations.ipr03_a.spec import (
    CALIBRATION_CARRIED_ROOT,
    CANONICAL_DIRECTION_DIR,
    CONTROL_DIR,
    DISCRIMINANT_DIRECTIONS,
    ENSEMBLE_FAMILIES,
    EXPLORATORY_ENSEMBLE_SIZE,
    FN2_LOCK_PATH,
    MEMBERSHIP_PATH,
    NATURAL_CONTRAST_PATH,
    SAMPLE_RECORD_IDS_SHA256,
    T011_PROBES_PATH,
    TARGET_DIRECTION_NAME,
)
from routerinterp.representations.remote_fs import FORBIDDEN_REMOTE_PATHS

RUNTIME_SOURCE_FILES = (
    "src/routerinterp/instrumentation/conditions.py",
    "src/routerinterp/representations/ipr03_r4/engineering_model.py",
    "src/routerinterp/representations/ipr03_r2/bf16_realization.py",
    "src/routerinterp/fidelity/numerical_policy.py",
    "src/routerinterp/representations/ipr03_a/spec.py",
    "src/routerinterp/representations/ipr03_a/execution.py",
    "src/routerinterp/representations/ipr03_a/fidelity.py",
    "src/routerinterp/representations/ipr03_a/directions.py",
    "src/routerinterp/representations/ipr03_a/readout.py",
    "src/routerinterp/representations/ipr03_a/packaging.py",
    "src/routerinterp/representations/ipr03_a/worker.py",
    "src/routerinterp/representations/ipr03_a/lifecycle.py",
    "modal_jobs/ipr03_a_gpu.py",
)


def required_runtime_files(root: Path | None = None) -> list[str]:
    base = Path(root or repo_root())
    files = [
        "pyproject.toml",
        "configs/dataset.toml",
        "configs/dataset_qc.toml",
        "configs/model.toml",
        FN2_LOCK_PATH,
        MEMBERSHIP_PATH,
        T011_PROBES_PATH,
        NATURAL_CONTRAST_PATH,
        "execution_records/t011/artifact_hashes.json",
        "execution_records/ipr_03_canonical_directions/canonical_manifest.json",
        "execution_records/ipr_03_prelaunch/controls/control_manifest.json",
        "execution_records/ipr_03_prelaunch/validation_evaluation_plan.json",
        f"{CANONICAL_DIRECTION_DIR}/{TARGET_DIRECTION_NAME}.npy",
        f"{CANONICAL_DIRECTION_DIR}/desperation_versus_other_affect__iter_0_meta.json",
    ]
    for name in DISCRIMINANT_DIRECTIONS:
        files.append(f"{CANONICAL_DIRECTION_DIR}/{name}.npy")
    for family in ENSEMBLE_FAMILIES:
        files.append(f"{CONTROL_DIR}/{family}.json")
        for index in range(EXPLORATORY_ENSEMBLE_SIZE):
            files.append(f"{CONTROL_DIR}/{family}__{index:02d}.npy")
    carried = sorted(
        (base / CALIBRATION_CARRIED_ROOT).glob("chunk_carried_bf16_incumbent_*.json")
    )
    files.extend(str(path.relative_to(base)) for path in carried)
    files.extend(RUNTIME_SOURCE_FILES)
    return files


def _forbidden(rel: str) -> bool:
    return rel in FORBIDDEN_REMOTE_PATHS or "test_sealed" in rel or "/test/" in rel


def verify_remote_packaging(root: Path | None = None) -> dict[str, Any]:
    """Fail closed if a required runtime file is missing or sealed-test listed."""
    base = Path(root or repo_root())
    required = required_runtime_files(base)
    missing = [rel for rel in required if not (base / rel).is_file()]
    forbidden_listed = [rel for rel in required if _forbidden(rel)]
    sample = select_exploratory_sample(base)
    n_carried = sum(1 for rel in required if "chunk_carried_bf16_incumbent_" in rel)
    if n_carried != 16:
        missing.append(
            f"calibration carried-state archive has {n_carried} chunks, expected 16"
        )
    ok = not missing and not forbidden_listed
    if not ok:
        raise PreflightError(
            "exploratory packaging incomplete: "
            + "; ".join((missing + forbidden_listed)[:20])
        )
    return {
        "ok": True,
        "n_required_files": len(required),
        "required_files": required,
        "missing": missing,
        "forbidden_listed": forbidden_listed,
        "n_calibration_carried_chunks": n_carried,
        "sample_record_ids_sha256": sample["record_ids_sha256"],
        "payload_supplied": [
            "git_commit_sha",
            "run_id",
            "attempt_id",
            "validation prompt texts from the launch payload, not test_sealed",
            "record-id and text-hash authentication of the 24 locked prompts",
        ],
        "local_only_not_in_image": [
            "data/prepared/development/records.jsonl",
            "configs/authorizations.toml",
        ],
        "forbidden_in_image": list(FORBIDDEN_REMOTE_PATHS),
        "sealed_test_data_forbidden": True,
        "lesson_from_relative_dose_integrity_failure": (
            "The relative-dose worker omitted 16 calibration carried-state "
            "chunks. This checklist enumerates those chunks and every other "
            "runtime file required before a later authorized launch."
        ),
        "paid_execution_authorized": False,
    }


def verify_isolated_replica(root: Path | None = None) -> dict[str, Any]:
    """Copy required files into an isolated replica and re-verify completeness."""
    base = Path(root or repo_root())
    packaging = verify_remote_packaging(base)
    required = list(packaging["required_files"])
    with tempfile.TemporaryDirectory(prefix="ipr03-a-replica-") as tmp:
        replica = Path(tmp) / "replica"
        replica.mkdir()
        for rel in required:
            source = base / rel
            dest = replica / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        missing = [rel for rel in required if not (replica / rel).is_file()]
        sealed = [
            str(path.relative_to(replica))
            for path in replica.rglob("*")
            if path.is_file() and _forbidden(str(path.relative_to(replica)))
        ]
        if missing or sealed:
            raise PreflightError(
                "isolated replica packaging incomplete: "
                + "; ".join((missing + sealed)[:20])
            )
        previous = os.environ.get("ROUTERINTERP_ROOT")
        os.environ["ROUTERINTERP_ROOT"] = str(replica)
        try:
            replica_check = verify_remote_packaging(replica)
        finally:
            if previous is None:
                os.environ.pop("ROUTERINTERP_ROOT", None)
            else:
                os.environ["ROUTERINTERP_ROOT"] = previous
    if replica_check["sample_record_ids_sha256"] != SAMPLE_RECORD_IDS_SHA256:
        raise PreflightError("replica sample hash differs from the pin")
    return {
        "ok": True,
        "n_required_files": packaging["n_required_files"],
        "replica_n_required_files": replica_check["n_required_files"],
        "n_calibration_carried_chunks": packaging["n_calibration_carried_chunks"],
        "sealed_test_absent": True,
        "sample_record_ids_sha256": SAMPLE_RECORD_IDS_SHA256,
        "paid_execution_authorized": False,
    }
