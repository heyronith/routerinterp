"""Execute dependency loading from an isolated filesystem replica."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.directions import load_exploratory_directions
from routerinterp.representations.ipr03_a.dose import load_calibration_states
from routerinterp.representations.ipr03_a.natural import load_natural_reference_pattern
from routerinterp.representations.ipr03_a.packaging import verify_remote_packaging
from routerinterp.representations.ipr03_a.readout import (
    load_desperation_probe_folds,
    score_independent_readout,
)
from routerinterp.representations.ipr03_a.sampling import select_exploratory_sample
from routerinterp.representations.ipr03_a.spec import (
    H2_H3_READOUT_ITERATION,
    N_DIRECTIONS,
    SAMPLE_RECORD_IDS_SHA256,
)


def execute_replica_loads(root: Path | None = None) -> dict[str, Any]:
    """Import and load packaged runtime dependencies from the active root."""
    base = Path(root or repo_root())
    packaging = verify_remote_packaging(base)
    directions = load_exploratory_directions(base)
    sample = select_exploratory_sample(base)
    calibration = load_calibration_states(base)
    folds = load_desperation_probe_folds(base, iteration=H2_H3_READOUT_ITERATION)
    natural = load_natural_reference_pattern(base)
    scored = score_independent_readout(
        np.zeros(1536, dtype=np.float64),
        iteration=H2_H3_READOUT_ITERATION,
        root=base,
    )
    if len(directions) != N_DIRECTIONS:
        raise PreflightError("replica direction load did not return 25 directions")
    if sample["record_ids_sha256"] != SAMPLE_RECORD_IDS_SHA256:
        raise PreflightError("replica sample hash differs from the pin")
    if len(calibration) != 16:
        raise PreflightError("replica calibration load did not return 16 states")
    if len(folds) != 5:
        raise PreflightError("replica T011 iteration-2 probe load is incomplete")
    if scored["iteration"] != H2_H3_READOUT_ITERATION:
        raise PreflightError("replica readout did not use iteration 2")
    return {
        "ok": True,
        "root": str(base),
        "n_required_files": packaging["n_required_files"],
        "n_directions": len(directions),
        "n_calibration_states": len(calibration),
        "n_probe_folds": len(folds),
        "sample_record_ids_sha256": sample["record_ids_sha256"],
        "natural_contrast_file_sha256": natural["file_sha256"],
        "readout_iteration": scored["iteration"],
        "readout_method": scored["method"],
        "executed_dependency_loading": True,
        "sealed_test_accessed": False,
        "paid_execution_authorized": False,
    }


if __name__ == "__main__":
    report = execute_replica_loads()
    if not report["ok"]:
        raise SystemExit(1)
