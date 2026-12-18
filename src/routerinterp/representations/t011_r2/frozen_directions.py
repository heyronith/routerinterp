"""Load frozen T011-R1 full-discovery directions for reporting diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.representations.t011_r2.contrasts import FROZEN_DIRECTION_KEY_PREFIX
from routerinterp.representations.t011_r2.spec import (
    N_ITERATIONS,
    PARENT_EVIDENCE_DIRNAME,
    PRESCRIBED_CONTRASTS,
)


def directions_json_path(root: Path) -> Path:
    return root / "execution_records" / PARENT_EVIDENCE_DIRNAME / "directions.json"


def load_frozen_full_directions(
    root: Path,
    *,
    contrasts: tuple[str, ...] = PRESCRIBED_CONTRASTS,
    n_iterations: int = N_ITERATIONS,
) -> dict[str, dict[int, np.ndarray]]:
    """Return ``{contrast: {iteration: unit_vector}}`` from T011-R1 evidence.

    Missing keys raise; callers that want optional diagnostics should catch.
    """
    path = directions_json_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"frozen T011-R1 directions missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[int, np.ndarray]] = {}
    for contrast in contrasts:
        prefix = FROZEN_DIRECTION_KEY_PREFIX[contrast]
        by_iter: dict[int, np.ndarray] = {}
        for iteration in range(n_iterations):
            key = f"{prefix}/iterations/{iteration}/direction/full_direction"
            if key not in payload:
                raise KeyError(f"frozen direction key missing: {key}")
            vec = np.asarray(payload[key], dtype=float)
            if vec.ndim != 1 or vec.size == 0 or not np.isfinite(vec).all():
                raise ValueError(f"invalid frozen direction at {key}")
            by_iter[iteration] = vec
        out[contrast] = by_iter
    return out


def frozen_projection_ranges(
    projections: np.ndarray,
    categories: list[str],
    *,
    focus_categories: tuple[str, ...] = ("relaxation", "calmness"),
) -> dict[str, Any]:
    """Compact full-discovery-style projection range diagnostics."""
    report: dict[str, Any] = {}
    for cat in focus_categories:
        idx = [i for i, c in enumerate(categories) if c == cat]
        if not idx:
            continue
        vals = np.asarray(projections[idx], dtype=float)
        report[cat] = {
            "n": int(vals.size),
            "mean": float(vals.mean()) if vals.size else None,
            "sd": float(vals.std(ddof=0)) if vals.size else None,
            "percentiles": {
                str(p): float(np.percentile(vals, p))
                for p in (1, 5, 25, 50, 75, 95, 99)
            }
            if vals.size
            else None,
        }
    return report
