"""Load the 25 locked exploratory directions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.dose import load_target_direction
from routerinterp.representations.ipr03_a.spec import (
    CONTROL_DIR,
    CONTROL_MANIFEST_SHA256,
    DISCRIMINANT_DIRECTIONS,
    ENSEMBLE_FAMILIES,
    EXPLORATORY_ENSEMBLE_SIZE,
    N_DIRECTIONS,
    TARGET_DIRECTION_NAME,
)
from routerinterp.representations.ipr03_r5.canonical_directions import (
    array_sha256,
    load_canonical_direction,
    sha256_file,
    verify_canonical_directions,
)


def _unit(vector: np.ndarray, *, name: str) -> np.ndarray:
    unit = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(unit))
    if norm <= 0.0:
        raise PreflightError(f"direction {name} has zero norm")
    return unit / norm


def authenticate_exploratory_directions(
    root: Path | None = None,
) -> dict[str, Any]:
    base = Path(root or repo_root())
    verify_canonical_directions(base)
    manifest_path = base / CONTROL_DIR / "control_manifest.json"
    if sha256_file(manifest_path) != CONTROL_MANIFEST_SHA256:
        raise PreflightError("control manifest hash differs from the pin")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ensembles = dict(manifest.get("ensembles") or {})
    verified_files = []
    for family in ENSEMBLE_FAMILIES:
        meta = ensembles.get(family)
        if not isinstance(meta, dict):
            raise PreflightError(f"control manifest omits family {family}")
        family_path = base / CONTROL_DIR / f"{family}.json"
        if sha256_file(family_path) != str(meta["meta_sha256"]):
            raise PreflightError(f"control family metadata hash differs: {family}")
        payload = json.loads(family_path.read_text(encoding="utf-8"))
        if payload.get("ensemble_sha256") != meta.get("ensemble_sha256"):
            raise PreflightError(f"control ensemble hash differs: {family}")
        by_path = {
            str(item["path"]): item for item in list(payload.get("files") or [])
        }
        for index in range(EXPLORATORY_ENSEMBLE_SIZE):
            name = f"{family}__{index:02d}.npy"
            item = by_path.get(name)
            if item is None:
                raise PreflightError(f"control family metadata omits {name}")
            path = base / CONTROL_DIR / name
            if not path.is_file():
                raise PreflightError(f"missing control direction {name}")
            if sha256_file(path) != str(item["sha256"]):
                raise PreflightError(f"control file hash differs: {name}")
            array = np.load(path)
            if array_sha256(array) != str(item["array_sha256"]):
                raise PreflightError(f"control array hash differs: {name}")
            verified_files.append(name)
    return {
        "ok": True,
        "control_manifest_sha256": CONTROL_MANIFEST_SHA256,
        "n_verified_control_files": len(verified_files),
        "verified_control_files": verified_files,
    }


def require_production_directions(
    payload: dict[str, Any],
    *,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    if payload.get("directions") is not None:
        raise PreflightError("production worker refuses caller-supplied directions")
    authenticate_exploratory_directions(root)
    return load_exploratory_directions(root)


def load_exploratory_directions(root: Path | None = None) -> list[dict[str, Any]]:
    base = Path(root or repo_root())
    authenticate_exploratory_directions(base)
    rows: list[dict[str, Any]] = [
        {
            "name": TARGET_DIRECTION_NAME,
            "family": "treatment",
            "draw": None,
            "is_treatment": True,
            "vector": load_target_direction(base),
        }
    ]
    for name in DISCRIMINANT_DIRECTIONS:
        rows.append(
            {
                "name": name,
                "family": "discriminant",
                "draw": None,
                "is_treatment": False,
                "vector": _unit(load_canonical_direction(name, base), name=name),
            }
        )
    for family in ENSEMBLE_FAMILIES:
        for index in range(EXPLORATORY_ENSEMBLE_SIZE):
            path = base / CONTROL_DIR / f"{family}__{index:02d}.npy"
            if not path.is_file():
                raise PreflightError(f"missing control direction {path.name}")
            rows.append(
                {
                    "name": f"{family}__{index:02d}",
                    "family": family,
                    "draw": index,
                    "is_treatment": False,
                    "vector": _unit(np.load(path), name=path.name),
                }
            )
    if len(rows) != N_DIRECTIONS:
        raise PreflightError(
            f"expected {N_DIRECTIONS} exploratory directions, found {len(rows)}"
        )
    return rows
