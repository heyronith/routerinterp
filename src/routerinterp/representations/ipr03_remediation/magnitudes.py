"""Establish intervention magnitudes on authenticated discovery states."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.bf16_realization import (
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import isotropic_controls
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_remediation.inference import (
    load_archived_engineering_result,
)
from routerinterp.representations.ipr03_remediation.precision import (
    realized_fp32_perturbation,
)
from routerinterp.representations.ipr03_remediation.spec import (
    BF16_OPERATIONAL_FLOOR,
    CANDIDATE_BF16_DOSES,
    FAILED_EVALUATION_RECORD_IDS,
    N_ISOTROPIC_CONTROLS,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
    SELECTION_EVIDENCE,
)


def _unit(direction: np.ndarray) -> np.ndarray:
    flat = np.asarray(direction, dtype=np.float64).reshape(-1)
    return flat / float(np.linalg.norm(flat))


def authenticate_failed_evaluation_states(root: Path) -> dict[str, Any]:
    discovery = load_authenticated_discovery(root)
    index = {str(row["record_id"]): i for i, row in enumerate(discovery["records"])}
    features = np.asarray(discovery["features_by_iter"][0], dtype=np.float64)
    result = load_archived_engineering_result(root)
    expected = [
        float(item["carried_state_norm"])
        for item in result["p2f1"]["doses"][0]["controls_matched_by_prompt"]
    ]
    states = []
    for rid, norm in zip(FAILED_EVALUATION_RECORD_IDS, expected, strict=True):
        if rid not in index:
            raise PreflightError(f"evaluation record missing: {rid}")
        state = features[index[rid]].reshape(-1)
        measured = float(np.linalg.norm(state))
        if abs(measured - norm) > 1e-9:
            raise PreflightError(
                f"carried-state norm mismatch for {rid}: {measured} != {norm}"
            )
        states.append(state)
    return {
        "ok": True,
        "authentication": "t010_b_r1 last-token hashes and GPU carried-state norms",
        "record_ids": list(FAILED_EVALUATION_RECORD_IDS),
        "states": states,
        "carried_state_norms": expected,
    }


def _partition_states(
    root: Path, record_ids: list[str]
) -> list[np.ndarray]:
    discovery = load_authenticated_discovery(root)
    index = {str(row["record_id"]): i for i, row in enumerate(discovery["records"])}
    features = np.asarray(discovery["features_by_iter"][0], dtype=np.float64)
    states = []
    for rid in record_ids:
        if rid not in index:
            raise PreflightError(f"partition record missing from discovery: {rid}")
        states.append(features[index[rid]].reshape(-1))
    return states


def _measure_family(
    states: list[np.ndarray],
    directions: list[np.ndarray],
    dose: float,
    *,
    backend: str,
) -> dict[str, Any]:
    accepted = 0
    total = 0
    min_cosine = 1.0
    min_ratio = 1e9
    measure = (
        realized_bf16_perturbation
        if backend == "bf16"
        else realized_fp32_perturbation
    )
    for state in states:
        for direction in directions:
            measured = measure(state, np.asarray(direction) * float(dose))
            total += 1
            accepted += int(bool(measured["accepted_dose"]))
            min_cosine = min(min_cosine, float(measured["directional_cosine"]))
            min_ratio = min(min_ratio, float(measured["realized_over_requested"]))
    return {
        "dose": float(dose),
        "backend": backend,
        "n_realizations": total,
        "n_accepted": accepted,
        "all_accepted": accepted == total and total > 0,
        "min_directional_cosine": min_cosine,
        "min_realized_over_requested": min_ratio,
    }


def _empirical_floor(
    states: list[np.ndarray],
    directions: list[np.ndarray],
    *,
    backend: str,
    start: float = 0.25,
    stop: float = 2.0,
    step: float = 0.001,
) -> dict[str, Any]:
    dose = float(start)
    last_reject = None
    while dose <= stop + 1e-12:
        row = _measure_family(states, directions, dose, backend=backend)
        if row["all_accepted"]:
            return {
                "ok": True,
                "backend": backend,
                "empirical_floor": float(dose),
                "previous_rejected_dose": last_reject,
                "accepted_row": row,
            }
        last_reject = float(dose)
        dose = round(dose + step, 3)
    raise PreflightError(
        f"{backend} fidelity floor was not reached by dose {stop}"
    )


def establish_magnitudes(
    root: Path,
    partitions: dict[str, Any],
    natural_sd: dict[str, float],
) -> dict[str, Any]:
    """Calibrate BF16/FP32 magnitudes on reserved calibration states.

    Jacobian-direction floors cannot be measured until the pretrained
    routing Jacobian is constructed. The same fidelity rule is registered
    for that later calibration.
    """
    authenticated = authenticate_failed_evaluation_states(root)
    calibration_states = _partition_states(
        root, list(partitions["calibration_record_ids"])
    )
    selection = json.loads(
        (Path(root) / SELECTION_EVIDENCE).read_text(encoding="utf-8")
    )
    expert = _unit(np.asarray(selection["direction"], dtype=np.float64))
    controls = [
        _unit(item)
        for item in isotropic_controls(
            int(expert.shape[0]), N_ISOTROPIC_CONTROLS, seed=20261223
        )
    ]
    treatment_and_controls = [expert, *controls]
    bf16_floor = _empirical_floor(
        calibration_states, treatment_and_controls, backend="bf16"
    )
    fp32_floor = _empirical_floor(
        calibration_states,
        treatment_and_controls,
        backend="fp32",
        start=0.25,
        stop=0.25,
        step=0.001,
    )
    diagnostic_doses = [0.25, BF16_OPERATIONAL_FLOOR, 1.125, 2.0]
    calibration_rows = []
    for dose in diagnostic_doses:
        calibration_rows.append(
            {
                "dose": float(dose),
                "bf16_treatment": _measure_family(
                    calibration_states, [expert], dose, backend="bf16"
                ),
                "bf16_controls": _measure_family(
                    calibration_states, controls, dose, backend="bf16"
                ),
                "fp32_treatment": _measure_family(
                    calibration_states, [expert], dose, backend="fp32"
                ),
                "fp32_controls": _measure_family(
                    calibration_states, controls, dose, backend="fp32"
                ),
            }
        )
    expert_sd = float(natural_sd["expert_targeted_direction"])
    natural_cap = 2.0 * expert_sd
    proposed = []
    for dose in CANDIDATE_BF16_DOSES:
        row = _measure_family(
            calibration_states, treatment_and_controls, dose, backend="bf16"
        )
        proposed.append(
            {
                "dose": float(dose),
                "inside_natural_range": bool(dose <= natural_cap),
                "bf16_all_treatment_and_controls_accepted": row["all_accepted"],
                "min_directional_cosine": row["min_directional_cosine"],
                "min_realized_over_requested": row["min_realized_over_requested"],
            }
        )
    if not all(item["bf16_all_treatment_and_controls_accepted"] for item in proposed):
        raise PreflightError("proposed BF16 doses fail calibration fidelity")
    if not all(item["inside_natural_range"] for item in proposed):
        raise PreflightError("proposed doses exceed the natural representation range")
    return {
        "ok": True,
        "thresholds": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "failed_evaluation_states_authenticated": True,
        "failed_evaluation_authentication": authenticated["authentication"],
        "calibration_scope": (
            "iteration-0 last-token discovery features of the reserved "
            "calibration prompts; these are the authenticated intervention-site "
            "states used by the previous BF16 diagnosis"
        ),
        "n_calibration_states": len(calibration_states),
        "n_isotropic_controls": N_ISOTROPIC_CONTROLS,
        "treatment_direction": "frozen_expert_targeted_direction",
        "bf16_empirical_floor": bf16_floor,
        "fp32_empirical_floor": fp32_floor,
        "diagnostic_doses": calibration_rows,
        "natural_range": {
            "expert_targeted_discovery_sd": expert_sd,
            "cap_l2": natural_cap,
            "rule": (
                "A candidate dose is inside the natural representation range "
                "when its L2 magnitude does not exceed 2.0 discovery SD of "
                "the direction being applied."
            ),
        },
        "proposed_bf16_doses": proposed,
        "dose_0_25_bf16_status": "rejected_by_fidelity_thresholds",
        "operational_bf16_floor": BF16_OPERATIONAL_FLOOR,
        "jacobian_direction_magnitudes": {
            "established": False,
            "reason": (
                "The pretrained routing-Jacobian direction has not been "
                "constructed. After construction, calibration must apply the "
                "same all-prompt, all-control fidelity rule and the 2.0 "
                "discovery-SD cap on reserved calibration states."
            ),
        },
        "production_engineering_dose_grid_unchanged": [0.25, 1.125, 2.0],
        "not_a_reinterpretation_of_the_failed_campaign": True,
    }
