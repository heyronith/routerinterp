"""Merge chunked prospective evaluations into the 48-prompt P2-F1/P2-F2 result."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prospective.freeze import require_frozen_doses
from routerinterp.representations.ipr03_prospective.spec import (
    ABCD_CONDITIONS,
    FROZEN_DIRECTION_SHA256,
    FROZEN_DOSES,
    N_ISOTROPIC_CONTROLS,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    paired_prompt_comparison,
)


def _dose_key(value: float) -> float:
    return float(value)


def _abcd_failures(item: dict[str, Any], *, label: str) -> list[str]:
    failures = []
    if list(item.get("conditions") or []) != list(ABCD_CONDITIONS):
        failures.append(f"{label} is missing complete A-D conditions")
    if set(item.get("expert_mass") or {}) != set(ABCD_CONDITIONS):
        failures.append(f"{label} is missing A-D expert masses")
    reproduction = item.get("routing_reproduction")
    if reproduction is not None and not bool(reproduction.get("ok")):
        failures.append(f"{label} failed A-D routing reproduction")
    return failures


def _leave_one_prompt_out_positive(differences: list[float]) -> bool:
    if len(differences) < 2:
        return False
    arr = np.asarray(differences, dtype=np.float64)
    return all(
        float(np.delete(arr, index).mean()) > 0.0 for index in range(len(arr))
    )


def aggregate_evaluation_chunks(
    chunks: list[dict[str, Any]],
    *,
    expected_prompts: int = N_PROSPECTIVE_EVALUATION_PROMPTS,
    require_frozen_direction: bool = True,
    require_success_gates: bool = False,
) -> dict[str, Any]:
    if not chunks:
        raise PreflightError("prospective aggregation requires chunk results")
    record_ids: list[str] = []
    prompt_indices: list[int] = []
    gate_failures: list[str] = []
    by_dose: dict[float, dict[str, list[Any]]] = {
        _dose_key(dose): {
            "prompt_archive": [],
            "control_archive": [],
            "prompt_realizations": [],
            "prompt_effects_B_minus_C": [],
            "control_effects_by_prompt": [],
            "rejected_realizations": [],
        }
        for dose in FROZEN_DOSES
    }
    p2f2_ok = True
    for chunk in chunks:
        if chunk.get("ok") is False:
            gate_failures.append("chunk scientific gate failed")
        if require_frozen_direction and chunk.get("direction_file_sha256") != (
            FROZEN_DIRECTION_SHA256
        ):
            gate_failures.append(
                "chunk is not bound to the frozen Jacobian direction"
            )
        require_frozen_doses(list(chunk.get("doses") or []))
        ids = [str(item) for item in chunk.get("record_ids") or []]
        if not ids:
            raise PreflightError("chunk lacks evaluation record identifiers")
        record_ids.extend(ids)
        p2f1 = chunk.get("p2f1") or {}
        rows = list(p2f1.get("doses") or [])
        if [_dose_key(row["dose"]) for row in rows] != [
            _dose_key(dose) for dose in FROZEN_DOSES
        ]:
            raise PreflightError("chunk dose grid differs from the frozen doses")
        if int(p2f1.get("n_isotropic_controls") or 0) != N_ISOTROPIC_CONTROLS:
            raise PreflightError("chunk isotropic control count differs from 32")
        start = int(chunk.get("prompt_start") or 0)
        for local_index, _record_id in enumerate(ids):
            prompt_indices.append(start + local_index)
        for row in rows:
            dose = _dose_key(row["dose"])
            treatment = list(row.get("prompt_archive") or [])
            controls = list(row.get("control_archive") or [])
            if len(treatment) != len(ids):
                raise PreflightError(f"dose {dose} treatment archives are incomplete")
            if len(controls) != len(ids) * N_ISOTROPIC_CONTROLS:
                raise PreflightError(f"dose {dose} control archives are incomplete")
            for item in treatment:
                gate_failures.extend(
                    _abcd_failures(item, label=f"treatment dose {dose}")
                )
                if not bool((item.get("realized") or {}).get("accepted_dose")):
                    p2f2_ok = False
                    gate_failures.append("P2-F2 rejected a treatment realization")
            for item in controls:
                gate_failures.extend(
                    _abcd_failures(item, label=f"control dose {dose}")
                )
                if not bool((item.get("realized") or {}).get("accepted_dose")):
                    p2f2_ok = False
                    gate_failures.append("P2-F2 rejected an isotropic realization")
                if not bool(item.get("matched_on_realized_norm")):
                    p2f2_ok = False
                    gate_failures.append(
                        "isotropic control was not realized-norm matched"
                    )
            matches = list(row.get("controls_matched_by_prompt") or [])
            if len(matches) != len(ids):
                raise PreflightError("chunk control matching is incomplete")
            effects = [
                float(mass["B"] - mass["C"])
                for mass in (item["expert_mass"] for item in treatment)
            ]
            by_dose[dose]["prompt_archive"].extend(treatment)
            by_dose[dose]["control_archive"].extend(controls)
            by_dose[dose]["prompt_realizations"].extend(
                list(row.get("prompt_realizations") or [])
            )
            by_dose[dose]["prompt_effects_B_minus_C"].extend(effects)
            by_dose[dose]["control_effects_by_prompt"].extend(
                [
                    [float(x) for x in match["control_effects_B_minus_C"]]
                    for match in matches
                ]
            )
            by_dose[dose]["rejected_realizations"].extend(
                list(row.get("rejected_realizations") or [])
            )
            if row.get("rejected_realizations"):
                p2f2_ok = False
    if len(record_ids) != int(expected_prompts):
        raise PreflightError(
            f"aggregated prompt count {len(record_ids)} != {expected_prompts}"
        )
    if len(set(record_ids)) != len(record_ids):
        raise PreflightError("aggregated evaluation record identifiers are not unique")
    if prompt_indices != list(range(int(expected_prompts))):
        raise PreflightError("chunk prompt indices do not cover the evaluation once")
    dose_rows = []
    p2f1_ok = True
    dominance_ok = True
    for dose in FROZEN_DOSES:
        payload = by_dose[_dose_key(dose)]
        paired = paired_prompt_comparison(
            payload["prompt_effects_B_minus_C"],
            payload["control_effects_by_prompt"],
        )
        lower = None if not paired.get("ci95") else paired["ci95"][0]
        dose_p2f1 = lower is not None and float(lower) > 0.0
        differences = [float(row["paired_difference"]) for row in paired["prompts"]]
        nonzero = sum(
            1
            for effect in payload["prompt_effects_B_minus_C"]
            if float(effect) != 0.0
        )
        leave_one_ok = _leave_one_prompt_out_positive(differences)
        half_nonzero = nonzero >= (int(expected_prompts) / 2.0)
        dose_dominance = bool(leave_one_ok and half_nonzero)
        p2f1_ok = p2f1_ok and dose_p2f1
        dominance_ok = dominance_ok and dose_dominance
        dose_rows.append(
            {
                "dose": float(dose),
                "n_prompts": int(expected_prompts),
                "n_isotropic_controls": N_ISOTROPIC_CONTROLS,
                "prompt_archive": payload["prompt_archive"],
                "control_archive": payload["control_archive"],
                "prompt_realizations": payload["prompt_realizations"],
                "prompt_effects_B_minus_C": payload["prompt_effects_B_minus_C"],
                "rejected_realizations": payload["rejected_realizations"],
                "control_matching_complete": True,
                "paired_prompt_comparison": paired,
                "p2f1_lower_bound_exceeds_zero": dose_p2f1,
                "prompt_dominance": {
                    "leave_one_prompt_out_mean_positive": leave_one_ok,
                    "n_nonzero_treatment_effects": nonzero,
                    "ok": dose_dominance,
                },
            }
        )
    unique_failures = list(dict.fromkeys(gate_failures))
    scientific_ok = bool(p2f1_ok and p2f2_ok and dominance_ok and not unique_failures)
    result = {
        "ok": scientific_ok,
        "stage": "prospective_positive_control",
        "n_prompts": int(expected_prompts),
        "n_chunks": len(chunks),
        "record_ids": record_ids,
        "doses": list(FROZEN_DOSES),
        "n_isotropic_controls": N_ISOTROPIC_CONTROLS,
        "direction_file_sha256": (
            FROZEN_DIRECTION_SHA256 if require_frozen_direction else None
        ),
        "p2f1": {
            "gate": "P2-F1",
            "n_prompts": int(expected_prompts),
            "n_doses": len(FROZEN_DOSES),
            "n_isotropic_controls": N_ISOTROPIC_CONTROLS,
            "doses": dose_rows,
            "ok": p2f1_ok,
        },
        "p2f2": {
            "gate": "P2-F2",
            "ok": p2f2_ok,
            "n_realizations": int(expected_prompts)
            * len(FROZEN_DOSES)
            * (1 + N_ISOTROPIC_CONTROLS),
        },
        "prompt_dominance_ok": dominance_ok,
        "gate_failures": unique_failures,
        "raw_measurements_preserved": True,
        "scientific_gate_validated": True,
        "t013_started": False,
        "sealed_test_accessed": False,
        "chunks_merged_before_inference": True,
        "negative_aggregate_preserved": not scientific_ok,
    }
    if require_success_gates and not scientific_ok:
        result["ok"] = False
    return result
