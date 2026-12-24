"""Relative-dose numerical preflight on authentic carried states."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prospective.preflight import state_sha256
from routerinterp.representations.ipr03_r2.bf16_realization import (
    match_controls_on_realized_norm,
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import isotropic_controls
from routerinterp.representations.ipr03_relative.spec import (
    CONTROL_SEED,
    N_ISOTROPIC_CONTROLS,
    N_PREFLIGHT_PERTURBATIONS,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    RELATIVE_DOSES,
)


def evaluate_numerical_preflight(
    *,
    carried_states: list[Any],
    direction: np.ndarray,
    record_ids: list[str],
    doses: tuple[float, ...] = RELATIVE_DOSES,
    n_controls: int = N_ISOTROPIC_CONTROLS,
    seed: int = CONTROL_SEED,
    require_full_grid: bool = True,
) -> dict[str, Any]:
    if len(carried_states) != len(record_ids):
        raise PreflightError("preflight carried states do not match record identifiers")
    if require_full_grid and len(record_ids) != N_PROSPECTIVE_EVALUATION_PROMPTS:
        raise PreflightError("numerical preflight requires all 48 evaluation prompts")
    unit = np.asarray(direction, dtype=np.float64).reshape(-1)
    controls = isotropic_controls(int(unit.shape[0]), int(n_controls), seed=int(seed))
    rows = []
    failures = []
    n_perturbations = 0
    for prompt_index, (record_id, state) in enumerate(
        zip(record_ids, carried_states, strict=True)
    ):
        carried = np.asarray(state, dtype=np.float64).reshape(-1)
        digest = state_sha256(carried)
        carried_norm = float(np.linalg.norm(carried))
        for rho in doses:
            applied = float(rho) * carried_norm
            requested = unit * applied
            treatment = realized_bf16_perturbation(carried, requested)
            n_perturbations += 1
            treatment_row = {
                "record_id": record_id,
                "prompt_index": prompt_index,
                "relative_dose": float(rho),
                "dose": float(rho),
                "applied_absolute_dose": applied,
                "carried_state_norm": carried_norm,
                "kind": "treatment",
                "state_sha256": digest,
                "requested_norm": treatment["requested_norm"],
                "realized_norm": treatment["realized_norm"],
                "realized_over_requested": treatment["realized_over_requested"],
                "directional_cosine": treatment["directional_cosine"],
                "accepted_dose": bool(treatment["accepted_dose"]),
                "backend": treatment["backend"],
            }
            rows.append(treatment_row)
            if not treatment_row["accepted_dose"]:
                failures.append(
                    f"treatment P2-F2 failed for {record_id} at relative dose {rho}"
                )
            matched = match_controls_on_realized_norm(
                float(treatment["realized_norm"]),
                controls,
                original_state=carried,
            )
            for control_index, planned in enumerate(matched["controls"]):
                n_perturbations += 1
                scale = float(planned.get("scale") or 0.0)
                control_direction = controls[control_index]
                requested_control = (
                    control_direction
                    / float(np.linalg.norm(control_direction))
                    * scale
                )
                realized = realized_bf16_perturbation(carried, requested_control)
                rel = abs(
                    float(realized["realized_norm"]) - float(treatment["realized_norm"])
                ) / max(float(treatment["realized_norm"]), 1e-12)
                matched_ok = bool(planned.get("matched")) and rel <= float(
                    matched["atol_frac"]
                )
                control_row = {
                    "record_id": record_id,
                    "prompt_index": prompt_index,
                    "relative_dose": float(rho),
                    "dose": float(rho),
                    "applied_absolute_dose": applied,
                    "carried_state_norm": carried_norm,
                    "kind": "isotropic_control",
                    "control_index": control_index,
                    "state_sha256": digest,
                    "matched_scale": scale,
                    "requested_norm": realized["requested_norm"],
                    "realized_norm": realized["realized_norm"],
                    "realized_over_requested": realized["realized_over_requested"],
                    "directional_cosine": realized["directional_cosine"],
                    "accepted_dose": bool(realized["accepted_dose"]),
                    "realized_norm_relative_error": rel,
                    "matched_on_realized_norm": matched_ok,
                    "backend": realized["backend"],
                }
                rows.append(control_row)
                if not control_row["accepted_dose"]:
                    failures.append(
                        "control P2-F2 failed for "
                        f"{record_id} relative dose {rho} control {control_index}"
                    )
                if not matched_ok:
                    failures.append(
                        "control matching failed for "
                        f"{record_id} relative dose {rho} control {control_index}"
                    )
    expected = (
        N_PREFLIGHT_PERTURBATIONS
        if require_full_grid
        else len(record_ids) * len(doses) * (1 + n_controls)
    )
    if n_perturbations != expected:
        raise PreflightError(
            f"preflight perturbation count {n_perturbations} != {expected}"
        )
    unique_failures = list(dict.fromkeys(failures))
    return {
        "ok": not unique_failures,
        "stage": "numerical_preflight",
        "n_prompts": len(record_ids),
        "n_perturbations": n_perturbations,
        "record_ids": list(record_ids),
        "relative_doses": [float(dose) for dose in doses],
        "doses": [float(dose) for dose in doses],
        "n_isotropic_controls": int(n_controls),
        "control_seed": int(seed),
        "matching_algorithm": "realized_norm_binary_search",
        "arithmetic": "production_bf16_realized_perturbation",
        "nominal_dose_approximation": False,
        "dose_definition": "relative_rho_times_carried_state_norm",
        "rows": rows,
        "failures": unique_failures,
        "stop_before_intervention_if_failed": True,
        "dose_or_prompt_changes_forbidden": True,
    }
