"""Prospective dose selection from fidelity and natural representation range."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_calibration.spec import (
    BF16_POLICIES,
    CANDIDATE_DOSE_LADDER,
    N_ISOTROPIC_CONTROLS,
    N_REGISTERED_DOSES,
    NATURAL_RANGE_SD_CAP,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import isotropic_controls
from routerinterp.representations.ipr03_remediation.precision import (
    realized_fp32_perturbation,
)


def _measure(state: np.ndarray, delta: np.ndarray, policy: str) -> dict[str, Any]:
    if policy in BF16_POLICIES or policy == "bf16_incumbent":
        return realized_bf16_perturbation(state, delta)
    return realized_fp32_perturbation(state, delta)


def select_prospective_doses(
    states: list[np.ndarray],
    direction: np.ndarray,
    *,
    policy: str,
    discovery_sd: float,
    n_controls: int = N_ISOTROPIC_CONTROLS,
) -> dict[str, Any]:
    unit = np.asarray(direction, dtype=np.float64).reshape(-1)
    unit = unit / float(np.linalg.norm(unit))
    controls = isotropic_controls(int(unit.shape[0]), n_controls, seed=20261223)
    natural_cap = float(NATURAL_RANGE_SD_CAP) * float(discovery_sd)
    rows = []
    eligible = []
    for dose in CANDIDATE_DOSE_LADDER:
        accepted = True
        min_cosine = 1.0
        min_ratio = 1e9
        n_total = 0
        n_accepted = 0
        for state in states:
            for vector in [unit, *controls]:
                measured = _measure(state, np.asarray(vector) * float(dose), policy)
                n_total += 1
                cosine = float(measured["directional_cosine"])
                ratio = float(measured["realized_over_requested"])
                ok = bool(
                    measured["accepted_dose"]
                    and cosine >= REALIZED_COSINE_MIN
                    and ratio >= REALIZED_NORM_RATIO_MIN
                )
                n_accepted += int(ok)
                accepted &= ok
                min_cosine = min(min_cosine, cosine)
                min_ratio = min(min_ratio, ratio)
        inside = bool(float(dose) <= natural_cap)
        row = {
            "dose": float(dose),
            "all_treatment_and_controls_accepted": accepted,
            "inside_natural_range": inside,
            "n_accepted": n_accepted,
            "n_realizations": n_total,
            "min_directional_cosine": min_cosine,
            "min_realized_over_requested": min_ratio,
            "eligible": bool(accepted and inside),
        }
        rows.append(row)
        if row["eligible"]:
            eligible.append(float(dose))
    if len(eligible) < N_REGISTERED_DOSES:
        selected = list(eligible)
        complete = False
    else:
        selected = eligible[:N_REGISTERED_DOSES]
        complete = True
    return {
        "ok": True,
        "policy": policy,
        "thresholds": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "natural_cap_l2": natural_cap,
        "discovery_sd": float(discovery_sd),
        "candidate_rows": rows,
        "eligible_doses": eligible,
        "selected_doses": selected,
        "three_dose_selection_complete": complete,
        "eligible_for_campaign": complete,
        "production_engineering_dose_grid_unchanged": True,
        "routing_effects_used": False,
        "treatment_and_controls_checked_against_registered_thresholds": True,
    }


def require_calibration_states(states: list[np.ndarray], n_expected: int) -> None:
    if len(states) != int(n_expected):
        raise PreflightError(
            f"calibration requires {n_expected} carried states; got {len(states)}"
        )
    if any(np.asarray(state).size == 0 for state in states):
        raise PreflightError("calibration carried state is empty")
