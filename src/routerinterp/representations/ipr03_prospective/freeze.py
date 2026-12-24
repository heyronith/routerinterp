"""Freeze the calibrated BF16 FlashAttention Jacobian direction and doses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prospective.spec import (
    ATTENTION_BACKEND,
    CALIBRATION_DIRECTION_PATH,
    FROZEN_DIRECTION_SHA256,
    FROZEN_DOSES,
    NUMERICAL_POLICY,
    POLICY_DTYPE,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_calibrated_direction(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    path = root / CALIBRATION_DIRECTION_PATH
    if not path.is_file():
        raise PreflightError(f"calibrated direction is missing: {path}")
    digest = sha256_file(path)
    if digest != FROZEN_DIRECTION_SHA256:
        raise PreflightError(
            "calibrated Jacobian direction hash does not match the frozen SHA-256"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("policy") != NUMERICAL_POLICY:
        raise PreflightError("frozen direction is not the BF16 FlashAttention policy")
    direction = np.asarray(payload["direction"], dtype=np.float64).reshape(-1)
    if direction.size < 2:
        raise PreflightError("frozen direction is empty")
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or abs(norm - 1.0) > 1e-6:
        raise PreflightError("frozen Jacobian direction is not unit-normalized")
    return {
        "ok": True,
        "path": CALIBRATION_DIRECTION_PATH,
        "sha256": digest,
        "policy": NUMERICAL_POLICY,
        "attention_backend": ATTENTION_BACKEND,
        "dtype": POLICY_DTYPE,
        "n_construction_prompts": int(payload.get("n_construction_prompts") or 0),
        "dimension": int(direction.size),
        "unit_norm": norm,
        "direction": direction,
        "doses": list(FROZEN_DOSES),
    }


def require_frozen_doses(doses: list[float] | tuple[float, ...]) -> list[float]:
    observed = [float(x) for x in doses]
    expected = [float(x) for x in FROZEN_DOSES]
    if observed != expected:
        raise PreflightError(
            f"prospective doses {observed} differ from frozen doses {expected}"
        )
    return expected
