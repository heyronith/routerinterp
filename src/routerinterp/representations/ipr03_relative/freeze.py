"""Freeze the calibrated Jacobian direction and relative-dose grid."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prospective.freeze import (
    freeze_calibrated_direction as freeze_prospective_direction,
)
from routerinterp.representations.ipr03_relative.doses import (
    authenticate_calibration_median,
)
from routerinterp.representations.ipr03_relative.spec import (
    ATTENTION_BACKEND,
    FROZEN_DIRECTION_SHA256,
    RELATIVE_DOSES,
)


def freeze_calibrated_direction(root: Path | None = None) -> dict[str, Any]:
    frozen = freeze_prospective_direction(root)
    if frozen["sha256"] != FROZEN_DIRECTION_SHA256:
        raise PreflightError("relative-dose direction hash mismatch")
    median = authenticate_calibration_median(root)
    return {
        **{key: frozen[key] for key in frozen if key != "doses"},
        "attention_backend": ATTENTION_BACKEND,
        "relative_doses": list(RELATIVE_DOSES),
        "calibration_median": {
            key: median[key] for key in median if key != "ok"
        },
        "doses": list(RELATIVE_DOSES),
    }


def require_relative_doses(doses: list[float] | tuple[float, ...]) -> list[float]:
    observed = [float(x) for x in doses]
    expected = [float(x) for x in RELATIVE_DOSES]
    if observed != expected:
        raise PreflightError(
            f"relative doses {observed} differ from frozen relative doses {expected}"
        )
    return expected
