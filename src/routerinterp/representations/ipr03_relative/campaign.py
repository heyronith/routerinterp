"""Relative-dose P2-F1/P2-F2 campaign using per-prompt absolute doses."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prospective.preflight import state_sha256
from routerinterp.representations.ipr03_r1.spec import (
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (
    match_controls_on_realized_norm,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    abcd_comparison_metrics,
    isotropic_controls,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    EngineeringModel,
    paired_prompt_comparison,
    student_t_critical,
)
from routerinterp.representations.ipr03_r4.spec import MIN_ENGINEERING_PACKS
from routerinterp.representations.ipr03_relative.spec import (
    CONTROL_SEED,
    N_ISOTROPIC_CONTROLS,
    RELATIVE_DOSES,
)


def _authenticate_pack_carried_state(
    pack: dict[str, Any],
    *,
    dim: int,
    expected_carried_hashes: dict[str, str] | None,
    record_ids: list[str] | None,
    local_pi: int,
    prompt_index: int,
    relative_dose: float,
    kind: str,
    carried_consistency: list[dict[str, Any]],
    control_index: int | None = None,
) -> np.ndarray:
    carried = pack.get("carried_state")
    if carried is None:
        raise PreflightError(
            f"prompt {prompt_index} {kind} pack did not return its genuine "
            "carried state"
        )
    carried_arr = np.asarray(carried, dtype=np.float64).reshape(-1)
    if carried_arr.shape[0] != dim:
        raise PreflightError(
            f"carried state dim {carried_arr.shape[0]} != direction dim {dim}"
        )
    if expected_carried_hashes is None:
        return carried_arr
    if record_ids is None:
        raise PreflightError(
            "carried-state consistency requires record identifiers"
        )
    record_id = str(record_ids[local_pi])
    digest = state_sha256(carried_arr)
    expected = expected_carried_hashes.get(record_id)
    matched = expected == digest
    row = {
        "record_id": record_id,
        "relative_dose": float(relative_dose),
        "kind": kind,
        "observed_sha256": digest,
        "expected_sha256": expected,
        "consistent": matched,
    }
    if control_index is not None:
        row["control_index"] = int(control_index)
    carried_consistency.append(row)
    if not matched:
        raise PreflightError(
            f"{kind} carried state differs from authenticated "
            f"preflight state for {record_id}"
        )
    return carried_arr


def run_relative_p2_campaign(
    model: EngineeringModel,
    *,
    token_batches: list[Any],
    frozen_direction: np.ndarray,
    relative_doses: list[float] | tuple[float, ...] = RELATIVE_DOSES,
    n_controls: int = N_ISOTROPIC_CONTROLS,
    seed: int = CONTROL_SEED,
    enforce_full_grid: bool = True,
    prompt_indices: list[int] | None = None,
    expected_carried_hashes: dict[str, str] | None = None,
    record_ids: list[str] | None = None,
) -> dict[str, Any]:
    direction = np.asarray(frozen_direction, dtype=np.float64).reshape(-1)
    prompt_ids = (
        list(range(len(token_batches)))
        if prompt_indices is None
        else [int(index) for index in prompt_indices]
    )
    if len(prompt_ids) != len(token_batches):
        raise PreflightError("prompt indices do not match the token batches")
    if record_ids is not None and len(record_ids) != len(token_batches):
        raise PreflightError("record identifiers do not match the token batches")
    dim = int(direction.shape[0])
    if enforce_full_grid and len(token_batches) < P2F1_MIN_PROMPTS:
        raise PreflightError(
            f"P2-F1 requires ≥{P2F1_MIN_PROMPTS} prompts, got {len(token_batches)}"
        )
    dose_list = [float(dose) for dose in relative_doses]
    if enforce_full_grid and len(dose_list) < P2F1_MIN_DOSES:
        raise PreflightError(f"P2-F1 requires ≥{P2F1_MIN_DOSES} doses")
    if not dose_list:
        raise PreflightError("relative-dose campaign requires at least one dose")
    controls = isotropic_controls(dim, n_controls, seed=seed)
    dose_rows = []
    n_packs = 0
    carried_consistency = []
    for rho in dose_list:
        prompt_masses = []
        prompt_reinj = []
        prompt_realizations = []
        prompt_survival = []
        prompt_matches = []
        control_effects: list[float] = []
        prompt_archives = []
        control_archives = []
        rejected_realizations = []
        for local_pi, tokens in enumerate(token_batches):
            pi = prompt_ids[local_pi]
            treat = model.run_abcd_pack(
                tokens=tokens,
                direction=direction,
                dose=0.0,
                prompt_index=pi,
                relative_dose=float(rho),
            )
            n_packs += 1
            realized_treat = treat["realized"]
            if not realized_treat.get("accepted_dose"):
                rejected_realizations.append(
                    {
                        "prompt_index": pi,
                        "relative_dose": float(rho),
                        "kind": "treatment",
                        "realized_over_requested": realized_treat.get(
                            "realized_over_requested"
                        ),
                        "directional_cosine": realized_treat.get("directional_cosine"),
                    }
                )
            carried_arr = _authenticate_pack_carried_state(
                treat,
                dim=dim,
                expected_carried_hashes=expected_carried_hashes,
                record_ids=record_ids,
                local_pi=local_pi,
                prompt_index=pi,
                relative_dose=float(rho),
                kind="treatment",
                carried_consistency=carried_consistency,
            )
            carried_norm = float(np.linalg.norm(carried_arr))
            applied = float(realized_treat.get("applied_absolute_dose") or 0.0)
            expected_applied = float(rho) * carried_norm
            if abs(applied - expected_applied) > 1e-6 * max(1.0, expected_applied):
                raise PreflightError(
                    "applied absolute dose does not match relative dose times "
                    "the carried-state norm"
                )
            matched = match_controls_on_realized_norm(
                float(realized_treat["realized_norm"]),
                controls,
                original_state=carried_arr,
            )
            prompt_masses.append(treat["expert_mass"])
            prompt_reinj.append(treat["reinjection_post_norm"])
            prompt_realizations.append(realized_treat)
            prompt_survival.append(treat.get("reinjection") or {})
            prompt_archives.append(
                {
                    "prompt_index": pi,
                    "record_id": (
                        None if record_ids is None else record_ids[local_pi]
                    ),
                    "token_sequence_sha256": hashlib.sha256(
                        json.dumps(
                            [int(x) for x in np.asarray(tokens).reshape(-1)],
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest(),
                    "kind": "treatment",
                    "relative_dose": float(rho),
                    "applied_absolute_dose": applied,
                    "carried_state_norm": carried_norm,
                    "target_expert": treat.get("target_expert"),
                    "intervention_iteration": treat.get("intervention_iteration"),
                    "realized": realized_treat,
                    "condition_C_realization": treat.get("condition_C_realization"),
                    "routing_reproduction": treat.get("routing_reproduction"),
                    "expert_mass": treat["expert_mass"],
                    "expert_weight_profiles": treat.get("expert_weight_profiles"),
                    "reinjection": treat.get("reinjection"),
                    "conditions": ["A", "B", "C", "D"],
                }
            )
            n_control_matched = 0
            prompt_control_effects = []
            for ci, ctrl in enumerate(controls):
                planned = matched["controls"][ci]
                scale = float(planned.get("scale") or 0.0)
                cpack = model.run_abcd_pack(
                    tokens=tokens,
                    direction=ctrl,
                    dose=scale,
                    prompt_index=pi,
                )
                n_packs += 1
                _authenticate_pack_carried_state(
                    cpack,
                    dim=dim,
                    expected_carried_hashes=expected_carried_hashes,
                    record_ids=record_ids,
                    local_pi=local_pi,
                    prompt_index=pi,
                    relative_dose=float(rho),
                    kind="isotropic_control",
                    carried_consistency=carried_consistency,
                    control_index=ci,
                )
                actual = float(cpack["realized"]["realized_norm"])
                target = float(realized_treat["realized_norm"])
                rel = abs(actual - target) / max(target, 1e-12)
                control_matched = bool(planned.get("matched")) and rel <= float(
                    matched["atol_frac"]
                )
                if not cpack["realized"].get("accepted_dose"):
                    rejected_realizations.append(
                        {
                            "prompt_index": pi,
                            "control_index": ci,
                            "relative_dose": float(rho),
                            "kind": "isotropic_control",
                            "realized_over_requested": cpack["realized"].get(
                                "realized_over_requested"
                            ),
                            "directional_cosine": cpack["realized"].get(
                                "directional_cosine"
                            ),
                        }
                    )
                if control_matched:
                    n_control_matched += 1
                cm = cpack["expert_mass"]
                control_effects.append(float(cm["B"] - cm["C"]))
                prompt_control_effects.append(float(cm["B"] - cm["C"]))
                control_archives.append(
                    {
                        "prompt_index": pi,
                        "record_id": (
                            None if record_ids is None else record_ids[local_pi]
                        ),
                        "token_sequence_sha256": hashlib.sha256(
                            json.dumps(
                                [int(x) for x in np.asarray(tokens).reshape(-1)],
                                separators=(",", ":"),
                            ).encode()
                        ).hexdigest(),
                        "control_index": ci,
                        "kind": "isotropic_control",
                        "relative_dose": float(rho),
                        "target_expert": cpack.get("target_expert"),
                        "intervention_iteration": cpack.get("intervention_iteration"),
                        "requested_scale": scale,
                        "realized_norm_relative_error": rel,
                        "matched_on_realized_norm": control_matched,
                        "condition_C_realization": cpack.get("condition_C_realization"),
                        "routing_reproduction": cpack.get("routing_reproduction"),
                        "realized": cpack["realized"],
                        "expert_mass": cm,
                        "expert_weight_profiles": cpack.get("expert_weight_profiles"),
                        "reinjection": cpack.get("reinjection"),
                        "effect_B_minus_C": float(cm["B"] - cm["C"]),
                        "conditions": ["A", "B", "C", "D"],
                    }
                )
            prompt_matches.append(
                {
                    "prompt_index": pi,
                    "n_controls": len(controls),
                    "n_matched": n_control_matched,
                    "carried_state_norm": carried_norm,
                    "applied_absolute_dose": applied,
                    "control_effects_B_minus_C": prompt_control_effects,
                }
            )

        realized_ref = {
            key: float(np.mean([r[key] for r in prompt_realizations]))
            for key in (
                "requested_norm",
                "realized_norm",
                "realized_over_requested",
                "directional_cosine",
            )
        }
        realized_ref["accepted_dose"] = all(
            bool(r["accepted_dose"]) for r in prompt_realizations
        )
        realized_ref["backend"] = prompt_realizations[0].get("backend")
        realized_ref["definition"] = prompt_realizations[0].get("definition")
        treat_mass = {
            k: float(np.mean([m[k] for m in prompt_masses]))
            for k in ("A", "B", "C", "D")
        }
        abcd = abcd_comparison_metrics(expert_mass=treat_mass)
        ratios = [
            float(s["survival_ratio"])
            for s in prompt_survival
            if isinstance(s, dict) and "survival_ratio" in s
        ]
        if len(ratios) != len(token_batches):
            raise PreflightError("reinjection survival missing from an executed pack")
        reinj = {
            "ok": True,
            "boundary": "input_injection_before_and_after",
            "survival_ratio": float(np.mean(ratios)),
            "prompt_survival_ratio": ratios,
            "post_reinjection_realized_norm": float(np.mean(prompt_reinj)),
        }
        prompt_effects = [float(m["B"] - m["C"]) for m in prompt_masses]
        pe = np.asarray(prompt_effects, dtype=np.float64)
        mean_e = float(pe.mean())
        se = float(pe.std(ddof=1) / np.sqrt(len(pe))) if len(pe) > 1 else 0.0
        critical = student_t_critical(len(pe)) if len(pe) > 1 else 0.0
        ci_low, ci_high = mean_e - critical * se, mean_e + critical * se
        ctrl_arr = np.asarray(control_effects, dtype=np.float64)
        exceeds_controls = (
            mean_e > float(np.percentile(ctrl_arr, 95)) if len(ctrl_arr) else False
        )
        dose_rows.append(
            {
                "dose": float(rho),
                "relative_dose": float(rho),
                "realized": realized_ref,
                "controls_matched": int(sum(m["n_matched"] for m in prompt_matches)),
                "controls_matched_by_prompt": prompt_matches,
                "prompt_realizations": [
                    {
                        key: r[key]
                        for key in (
                            "requested_norm",
                            "realized_norm",
                            "realized_over_requested",
                            "directional_cosine",
                            "accepted_dose",
                            "backend",
                        )
                    }
                    | {
                        "applied_absolute_dose": r.get("applied_absolute_dose"),
                        "relative_dose": r.get("relative_dose"),
                    }
                    for r in prompt_realizations
                ],
                "abcd": abcd,
                "reinjection": reinj,
                "prompt_effects_B_minus_C": prompt_effects,
                "prompt_expert_mass": prompt_masses,
                "prompt_reinjection": prompt_survival,
                "control_effects_B_minus_C": control_effects,
                "ci95": [ci_low, ci_high],
                "ci_excludes_0": bool(ci_low > 0 or ci_high < 0),
                "exceeds_isotropic_controls": exceeds_controls,
                "prompt_archive": prompt_archives,
                "control_archive": control_archives,
                "rejected_realizations": rejected_realizations,
                "control_matching_complete": all(
                    match["n_matched"] == match["n_controls"]
                    for match in prompt_matches
                ),
                "paired_prompt_comparison": paired_prompt_comparison(
                    prompt_effects,
                    [match["control_effects_B_minus_C"] for match in prompt_matches],
                ),
            }
        )
    n_forwards = int(getattr(model, "n_condition_forwards", 0))
    if enforce_full_grid and n_packs < MIN_ENGINEERING_PACKS:
        raise PreflightError(
            f"relative-dose campaign executed {n_packs} packs, "
            f"below the {MIN_ENGINEERING_PACKS} minimum"
        )
    if expected_carried_hashes is not None:
        expected_n = len(token_batches) * len(dose_list) * (1 + n_controls)
        kinds = {row.get("kind") for row in carried_consistency}
        if (
            len(carried_consistency) != expected_n
            or kinds != {"treatment", "isotropic_control"}
        ):
            raise PreflightError(
                "authenticated carried-state consistency is incomplete for "
                "treatment and control packs"
            )
    return {
        "ok": True,
        "relative_doses": dose_list,
        "n_isotropic_controls": n_controls,
        "n_engineering_packs": n_packs,
        "n_condition_forwards": n_forwards,
        "carried_state_consistency": carried_consistency,
        "p2f1": {
            "gate": "P2-F1",
            "n_prompts": len(token_batches),
            "n_doses": len(dose_list),
            "n_isotropic_controls": n_controls,
            "doses": dose_rows,
        },
        "p2f2": {
            "gate": "P2-F2",
            "ok": all(
                bool(row["realized"]["accepted_dose"])
                and bool(row["control_matching_complete"])
                and not row["rejected_realizations"]
                for row in dose_rows
            ),
        },
    }
