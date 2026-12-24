"""Merge chunked prospective evaluations into the 48-prompt P2-F1/P2-F2 result."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prospective.dominance import (
    evaluate_dominance_gate,
)
from routerinterp.representations.ipr03_prospective.freeze import require_frozen_doses
from routerinterp.representations.ipr03_prospective.outcomes import (
    classify_prospective_outcome,
)
from routerinterp.representations.ipr03_prospective.spec import (
    ABCD_CONDITIONS,
    FROZEN_DIRECTION_SHA256,
    FROZEN_DOSES,
    N_ISOTROPIC_CONTROLS,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    abcd_comparison_metrics,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    paired_prompt_comparison,
)


def _dose_key(value: float) -> float:
    return float(value)


def _abcd_failures(
    item: dict[str, Any],
    *,
    label: str,
    require_routing_reproduction: bool,
) -> list[str]:
    failures = []
    if list(item.get("conditions") or []) != list(ABCD_CONDITIONS):
        failures.append(f"{label} is missing complete A-D conditions")
    if set(item.get("expert_mass") or {}) != set(ABCD_CONDITIONS):
        failures.append(f"{label} is missing A-D expert masses")
    reproduction = item.get("routing_reproduction")
    if require_routing_reproduction and (
        reproduction is None or not bool(reproduction.get("ok"))
    ):
        failures.append(f"{label} lacks pretrained routing-reproduction evidence")
    elif reproduction is not None and not bool(reproduction.get("ok")):
        failures.append(f"{label} failed A-D routing reproduction")
    return failures


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _dose_summary(
    *,
    treatment: list[dict[str, Any]],
    effects: list[float],
) -> dict[str, Any]:
    masses = [item["expert_mass"] for item in treatment]
    mean_mass = {
        cond: _mean([float(mass[cond]) for mass in masses]) for cond in ABCD_CONDITIONS
    }
    abcd = abcd_comparison_metrics(expert_mass=mean_mass)
    survival = [
        float((item.get("reinjection") or {}).get("survival_ratio"))
        for item in treatment
        if isinstance(item.get("reinjection"), dict)
        and "survival_ratio" in (item.get("reinjection") or {})
    ]
    b_minus_a = [float(mass["B"] - mass["A"]) for mass in masses]
    c_matches_a = [
        abs(float(mass["C"]) - float(mass["A"])) <= 1e-12 for mass in masses
    ]
    return {
        "mean_reinjection_survival": _mean(survival) if survival else None,
        "n_reinjection_survival": len(survival),
        "mean_B_minus_C": _mean(effects),
        "mean_B_minus_A": _mean(b_minus_a),
        "mean_D_minus_A": float(abcd["D_minus_A"]),
        "interaction": float(abcd["interaction"]),
        "C_matches_A_at_measured_sites": all(c_matches_a) if c_matches_a else False,
        "B_minus_C_equals_B_minus_A": bool(
            all(c_matches_a)
            and abs(_mean(effects) - _mean(b_minus_a)) <= 1e-12
        ),
        "abcd": abcd,
    }


def aggregate_evaluation_chunks(
    chunks: list[dict[str, Any]],
    *,
    expected_prompts: int = N_PROSPECTIVE_EVALUATION_PROMPTS,
    require_frozen_direction: bool = True,
    require_success_gates: bool = False,
    require_routing_reproduction: bool | None = None,
) -> dict[str, Any]:
    if not chunks:
        raise PreflightError("prospective aggregation requires chunk results")
    pretrained = bool(require_frozen_direction)
    if require_routing_reproduction is None:
        require_routing_reproduction = pretrained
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
            "control_matches": [],
        }
        for dose in FROZEN_DOSES
    }
    p2f2_ok = True
    integrity_ok = True
    for chunk in chunks:
        if chunk.get("ok") is False:
            gate_failures.append("chunk scientific gate failed")
            integrity_ok = False
        if require_frozen_direction and chunk.get("direction_file_sha256") != (
            FROZEN_DIRECTION_SHA256
        ):
            gate_failures.append(
                "chunk is not bound to the frozen Jacobian direction"
            )
            integrity_ok = False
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
                failures = _abcd_failures(
                    item,
                    label=f"treatment dose {dose}",
                    require_routing_reproduction=bool(require_routing_reproduction),
                )
                gate_failures.extend(failures)
                if failures:
                    integrity_ok = False
                if not bool((item.get("realized") or {}).get("accepted_dose")):
                    p2f2_ok = False
                    gate_failures.append("P2-F2 rejected a treatment realization")
            matched_flags = []
            for item in controls:
                failures = _abcd_failures(
                    item,
                    label=f"control dose {dose}",
                    require_routing_reproduction=bool(require_routing_reproduction),
                )
                gate_failures.extend(failures)
                if failures:
                    integrity_ok = False
                if not bool((item.get("realized") or {}).get("accepted_dose")):
                    p2f2_ok = False
                    gate_failures.append("P2-F2 rejected an isotropic realization")
                matched = bool(item.get("matched_on_realized_norm"))
                matched_flags.append(matched)
                if not matched:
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
            by_dose[dose]["control_matches"].extend(matched_flags)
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
    directional_ok = True
    mean_paired_positive = True
    for dose in FROZEN_DOSES:
        payload = by_dose[_dose_key(dose)]
        paired = paired_prompt_comparison(
            payload["prompt_effects_B_minus_C"],
            payload["control_effects_by_prompt"],
        )
        lower = None if not paired.get("ci95") else paired["ci95"][0]
        dose_p2f1 = lower is not None and float(lower) > 0.0
        differences = [float(row["paired_difference"]) for row in paired["prompts"]]
        dominance = evaluate_dominance_gate(
            treatment_effects=payload["prompt_effects_B_minus_C"],
            paired_differences=differences,
        )
        matching_complete = all(payload["control_matches"]) and bool(
            payload["control_matches"]
        )
        summary = _dose_summary(
            treatment=payload["prompt_archive"],
            effects=payload["prompt_effects_B_minus_C"],
        )
        mean_effect = float(summary["mean_B_minus_C"])
        mean_paired = _mean(differences)
        p2f1_ok = p2f1_ok and dose_p2f1
        dominance_ok = dominance_ok and bool(dominance["ok"])
        directional_ok = directional_ok and mean_effect > 0.0 and mean_paired > 0.0
        mean_paired_positive = mean_paired_positive and mean_paired > 0.0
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
                "control_matching_complete": matching_complete,
                "paired_prompt_comparison": paired,
                "p2f1_lower_bound_exceeds_zero": dose_p2f1,
                "prompt_dominance": dominance,
                "summary": summary,
                "inference_conditional_on_fixed_isotropic_ensemble": True,
            }
        )
    unique_failures = list(dict.fromkeys(gate_failures))
    classification = classify_prospective_outcome(
        numerical_ok=bool(p2f2_ok),
        integrity_ok=bool(integrity_ok and not unique_failures),
        directional_ok=bool(directional_ok),
        superiority_ok=bool(p2f1_ok),
        dominance_ok=bool(dominance_ok),
        mean_paired_positive=bool(mean_paired_positive),
    )
    scientific_ok = bool(classification["ok"])
    result = {
        "ok": scientific_ok,
        "outcome": classification["outcome"],
        "failure_class": classification["failure_class"],
        "outcome_classification": classification,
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
        "integrity_checks": {
            "C_and_D_are_integrity_checks": True,
            "independent_representation_routing_evidence": False,
            "B_minus_C_equals_B_minus_A_when_C_matches_A": True,
        },
        "inference_conditional_on_fixed_isotropic_ensemble": True,
        "routing_reproduction_required_for_pretrained_packs": bool(
            require_routing_reproduction
        ),
    }
    if require_success_gates and not scientific_ok:
        result["ok"] = False
    return result
