"""Live T011-R1 progress snapshots."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.representations.t011_r1.checkpoints import atomic_write_json


def write_progress(
    path: Path,
    *,
    contrast: str,
    iteration: int,
    completed_permutations: int,
    n_permutations: int,
    n_workers: int,
    stage: str,
) -> dict[str, Any]:
    payload = {
        "contrast": contrast,
        "iteration": iteration,
        "stage": stage,
        "completed_permutations": completed_permutations,
        "n_permutations": n_permutations,
        "n_workers": n_workers,
        "updated_at_utc": datetime.now(UTC).isoformat(),
    }
    atomic_write_json(path, payload)
    return payload
