"""Authenticate calibration median norm and quantify relative-dose range."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_relative.spec import (
    ARCHIVED_CHECKPOINT_DIR,
    AUTHENTICATED_DISCOVERY_SD,
    AUTHENTICATED_NATURAL_CAP_L2,
    CALIBRATION_FIDELITY_PATH,
    CALIBRATION_MEDIAN_NORM,
    NATURAL_RANGE_SD_CAP,
    ORIGINAL_ABSOLUTE_DOSES,
    RELATIVE_DOSES,
)


def _norm(state: Any) -> float:
    return float(np.linalg.norm(np.asarray(state, dtype=np.float64).reshape(-1)))


def load_calibration_carried_norms(root: Path | None = None) -> list[float]:
    root = Path(root) if root is not None else repo_root()
    files = sorted(
        glob.glob(
            str(
                root
                / ARCHIVED_CHECKPOINT_DIR
                / "chunk_carried_bf16_incumbent_*.json"
            )
        )
    )
    if len(files) != 16:
        raise PreflightError(
            f"calibration carried-state archive has {len(files)} chunks, expected 16"
        )
    norms = []
    for path in files:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if "state" not in payload:
            raise PreflightError(f"calibration chunk lacks carried state: {path}")
        norms.append(_norm(payload["state"]))
    return norms


def authenticate_calibration_median(root: Path | None = None) -> dict[str, Any]:
    norms = load_calibration_carried_norms(root)
    median = float(np.median(np.asarray(norms, dtype=np.float64)))
    if median != CALIBRATION_MEDIAN_NORM:
        raise PreflightError(
            "authenticated calibration median norm drifted from the locked value"
        )
    derived = tuple(float(dose) / median for dose in ORIGINAL_ABSOLUTE_DOSES)
    if derived != RELATIVE_DOSES:
        raise PreflightError(
            "relative doses drifted from the locked full-precision grid"
        )
    return {
        "ok": True,
        "n_calibration_states": len(norms),
        "calibration_median_norm": median,
        "original_absolute_doses": list(ORIGINAL_ABSOLUTE_DOSES),
        "relative_doses": list(RELATIVE_DOSES),
        "relative_dose_derivation": (
            "rho_k = original_absolute_dose_k / authenticated_calibration_median_norm"
        ),
        "rounded_percentages_registered": False,
        "full_numerical_precision_retained": True,
        "calibration_norm_min": float(min(norms)),
        "calibration_norm_max": float(max(norms)),
    }


def _level_range(
    *,
    rho: float,
    original_dose: float,
    norms: np.ndarray,
    natural_cap: float,
) -> dict[str, Any]:
    absolute = rho * norms
    return {
        "relative_dose": float(rho),
        "original_absolute_dose": float(original_dose),
        "n_states": int(norms.size),
        "absolute_dose_min": float(absolute.min()),
        "absolute_dose_median": float(np.median(absolute)),
        "absolute_dose_max": float(absolute.max()),
        "n_above_original_absolute_dose": int(np.sum(absolute > original_dose)),
        "n_above_original_absolute_2_0": int(np.sum(absolute > 2.0)),
        "n_above_natural_cap": int(np.sum(absolute > natural_cap)),
        "max_over_natural_cap": float(absolute.max() / natural_cap),
        "norm_that_reaches_natural_cap": float(natural_cap / rho),
        "norm_that_reaches_original_absolute_2_0": float(2.0 / rho),
    }


def quantify_natural_range_relationship(
    root: Path | None = None,
    *,
    retired_evaluation_norms: list[float] | None = None,
) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    fidelity = json.loads(
        (root / CALIBRATION_FIDELITY_PATH).read_text(encoding="utf-8")
    )
    discovery_sd = float(fidelity["discovery_sd"])
    natural_cap = float(fidelity["natural_cap_l2"])
    if discovery_sd != AUTHENTICATED_DISCOVERY_SD:
        raise PreflightError("authenticated discovery SD drifted")
    if natural_cap != AUTHENTICATED_NATURAL_CAP_L2:
        raise PreflightError("authenticated natural-range cap drifted")
    expected_cap = float(NATURAL_RANGE_SD_CAP) * discovery_sd
    if abs(expected_cap - natural_cap) > 1e-12:
        raise PreflightError(
            "natural-range cap is inconsistent with 2.0 x discovery SD"
        )
    cal_norms = np.asarray(load_calibration_carried_norms(root), dtype=np.float64)
    calibration_levels = [
        _level_range(
            rho=rho,
            original_dose=dose,
            norms=cal_norms,
            natural_cap=natural_cap,
        )
        for rho, dose in zip(RELATIVE_DOSES, ORIGINAL_ABSOLUTE_DOSES, strict=True)
    ]
    diagnostic_levels = None
    if retired_evaluation_norms is not None:
        eval_norms = np.asarray(retired_evaluation_norms, dtype=np.float64)
        diagnostic_levels = [
            _level_range(
                rho=rho,
                original_dose=dose,
                norms=eval_norms,
                natural_cap=natural_cap,
            )
            for rho, dose in zip(RELATIVE_DOSES, ORIGINAL_ABSOLUTE_DOSES, strict=True)
        ]
    calibration_exceeds = any(
        row["n_above_natural_cap"] > 0 for row in calibration_levels
    )
    return {
        "ok": True,
        "historical_rule": (
            "Calibration eligibility required each absolute strength level to "
            "lie inside 2.0 x discovery SD. The rule was applied to whole "
            "strength levels, not to individual prompts."
        ),
        "discovery_sd": discovery_sd,
        "natural_range_sd_cap": NATURAL_RANGE_SD_CAP,
        "natural_cap_l2": natural_cap,
        "original_absolute_doses_inside_cap": [
            float(dose) <= natural_cap for dose in ORIGINAL_ABSOLUTE_DOSES
        ],
        "relative_doses": list(RELATIVE_DOSES),
        "clipping_applied": False,
        "range_constraint_silently_relaxed": False,
        "calibration_design_basis": calibration_levels,
        "retired_evaluation_states_diagnostic_only": diagnostic_levels,
        "retired_evaluation_diagnostic_is_not_a_gate": True,
        "calibration_states_exceed_natural_cap": calibration_exceeds,
        "explicit_external_approval_required_for_revised_range_constraint": True,
        "range_constraint_revision_approved": False,
        "launch_blocked_pending_range_constraint_approval": True,
        "no_clipping_or_relaxation_without_approval": True,
    }
