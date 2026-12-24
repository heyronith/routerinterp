"""Load the 25 locked exploratory directions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.dose import load_target_direction
from routerinterp.representations.ipr03_a.spec import (
    CONTROL_DIR,
    DISCRIMINANT_DIRECTIONS,
    ENSEMBLE_FAMILIES,
    EXPLORATORY_ENSEMBLE_SIZE,
    N_DIRECTIONS,
    TARGET_DIRECTION_NAME,
)
from routerinterp.representations.ipr03_r5.canonical_directions import (
    load_canonical_direction,
)


def _unit(vector: np.ndarray, *, name: str) -> np.ndarray:
    unit = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(unit))
    if norm <= 0.0:
        raise PreflightError(f"direction {name} has zero norm")
    return unit / norm


def load_exploratory_directions(root: Path | None = None) -> list[dict[str, Any]]:
    base = Path(root or repo_root())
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
