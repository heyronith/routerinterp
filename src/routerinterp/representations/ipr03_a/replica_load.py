"""Execute dependency loading from an isolated filesystem replica."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any


def _resolved(path: str | Path) -> Path:
    return Path(path).resolve()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _original_repository_paths() -> set[Path]:
    original = os.environ.get("IPR03_A_REPLICA_ORIGINAL_ROOT")
    if not original:
        return set()
    original_path = _resolved(original)
    return {original_path, original_path / "src"}


def isolate_replica_sys_path() -> None:
    """Keep replica imports on the packaged tree. Refuse PYTHONPATH fallback."""
    original_paths = _original_repository_paths()
    pythonpath = os.environ.get("PYTHONPATH", "")
    for item in pythonpath.split(os.pathsep):
        if item and _resolved(item) in original_paths:
            raise RuntimeError(
                "replica execution fell back to the original repository"
            )
    cleaned: list[str] = []
    for item in sys.path:
        if item and _resolved(item) in original_paths:
            continue
        cleaned.append(item)
    replica_src = os.environ.get("PYTHONPATH", "").split(os.pathsep)[0]
    if replica_src:
        replica_src_resolved = str(_resolved(replica_src))
        cleaned = [
            replica_src_resolved,
            *[p for p in cleaned if p != replica_src_resolved],
        ]
    sys.path[:] = cleaned


isolate_replica_sys_path()

import numpy as np  # noqa: E402

from routerinterp.execution.budget import PreflightError  # noqa: E402
from routerinterp.execution.budget_types import repo_root  # noqa: E402
from routerinterp.representations.ipr03_a.directions import (  # noqa: E402
    authenticate_exploratory_directions,
    load_exploratory_directions,
)
from routerinterp.representations.ipr03_a.dose import load_calibration_states  # noqa: E402
from routerinterp.representations.ipr03_a.natural import (  # noqa: E402
    load_natural_reference_pattern,
)
from routerinterp.representations.ipr03_a.packaging import (  # noqa: E402
    verify_production_package,
)
from routerinterp.representations.ipr03_a.readout import (  # noqa: E402
    load_desperation_probe_folds,
    score_independent_readout,
)
from routerinterp.representations.ipr03_a.sampling import (  # noqa: E402
    select_exploratory_sample,
)
from routerinterp.representations.ipr03_a.spec import (  # noqa: E402
    H2_H3_READOUT_ITERATION,
    N_DIRECTIONS,
    SAMPLE_RECORD_IDS_SHA256,
)


def _prohibit_original_repository_fallback(base: Path) -> None:
    env_root = os.environ.get("ROUTERINTERP_ROOT")
    if not env_root:
        raise PreflightError("replica execution requires ROUTERINTERP_ROOT")
    if _resolved(env_root) != base.resolve():
        raise PreflightError("replica ROUTERINTERP_ROOT does not match the replica")
    original = os.environ.get("IPR03_A_REPLICA_ORIGINAL_ROOT")
    if original:
        original_path = _resolved(original)
        if original_path == base.resolve():
            raise PreflightError("replica root must not be the original repository")
        pythonpath = os.environ.get("PYTHONPATH", "")
        for item in pythonpath.split(os.pathsep):
            if item and _resolved(item) in {original_path, original_path / "src"}:
                raise PreflightError(
                    "replica execution fell back to the original repository"
                )
    import routerinterp

    loaded = Path(routerinterp.__file__).resolve()
    if not _is_within(loaded, base):
        raise PreflightError("replica execution fell back to the original repository")
    if not _is_within(Path(__file__), base):
        raise PreflightError("replica execution fell back to the original repository")
    if repo_root().resolve() != base.resolve():
        raise PreflightError("replica repo_root resolved outside the replica")


def execute_replica_loads(root: Path | None = None) -> dict[str, Any]:
    """Import and load packaged runtime dependencies from the active root."""
    base = Path(root or repo_root())
    _prohibit_original_repository_fallback(base)
    packaging = verify_production_package(base)
    authentication = authenticate_exploratory_directions(base)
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
        "n_required_files": packaging["n_files"],
        "n_canonical_manifest_files": packaging["n_canonical_manifest_files"],
        "n_directions": len(directions),
        "n_calibration_states": len(calibration),
        "n_probe_folds": len(folds),
        "sample_record_ids_sha256": sample["record_ids_sha256"],
        "natural_contrast_file_sha256": natural["file_sha256"],
        "readout_iteration": scored["iteration"],
        "readout_method": scored["method"],
        "authentication_ok": authentication["ok"],
        "executed_dependency_loading": True,
        "original_repository_fallback_prohibited": True,
        "sealed_test_accessed": False,
        "paid_execution_authorized": False,
        "gpu_model_loaded": False,
    }


if __name__ == "__main__":
    import json

    try:
        report = execute_replica_loads()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(report, sort_keys=True))
    if not report["ok"]:
        raise SystemExit(1)
