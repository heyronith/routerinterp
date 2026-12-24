"""Exploratory analysis of archived pilot packs. No confirmatory claims."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.estimands import (
    control_relative_feedback,
    h2_contrasts,
    h3_odd_even,
)
from routerinterp.representations.ipr03_a.natural import (
    h1_natural_correspondence,
    load_natural_reference_pattern,
    pattern_cosine,
)
from routerinterp.representations.ipr03_a.routing import classify_isotropic_sensitivity
from routerinterp.representations.ipr03_a.stats import (
    aggregate_topic_contrast,
    draw_level_contrasts,
)


def _readout_bc(pack: dict[str, Any]) -> float:
    return float(pack["readout"]["B"]) - float(pack["readout"]["C"])


def _readout_da(pack: dict[str, Any]) -> float:
    return float(pack["readout"]["D"]) - float(pack["readout"]["A"])


def _readout_ca(pack: dict[str, Any]) -> float:
    return float(pack["readout"]["C"]) - float(pack["readout"]["A"])


def analyze_prompt_packs(
    prompt_rows: list[dict[str, Any]],
    *,
    root: Any = None,
) -> dict[str, Any]:
    if not prompt_rows:
        raise PreflightError("analysis requires archived prompt packs")
    topics = [str(row["topic"]) for row in prompt_rows]
    treatment_bc = []
    treatment_da = []
    treatment_ca = []
    odd_values = []
    even_values = []
    isotropic_tvd = []
    treatment_tvd = []
    signed_shifts = []
    family_prompt_cosines: dict[str, list[float]] = {}
    reference = load_natural_reference_pattern(root)
    pattern = reference["pattern"]
    replay_cosines = []
    replay_sign = []
    draw_reports: dict[str, Any] = {}
    family_h2_bc: dict[str, list[float]] = {}
    family_h2_da: dict[str, list[float]] = {}
    family_h3_odd: dict[str, list[float]] = {}
    family_h3_even: dict[str, list[float]] = {}
    family_h1_tvd: dict[str, list[float]] = {}
    family_h1_draws: dict[str, list[dict[str, Any]]] = {}
    for row in prompt_rows:
        packs = list(row["packs"])
        treat_plus = next(
            pack
            for pack in packs
            if pack["is_treatment"] and float(pack["sign"]) == 1.0
        )
        treat_minus = next(
            pack
            for pack in packs
            if pack["is_treatment"] and float(pack["sign"]) == -1.0
        )
        controls_plus = [
            pack
            for pack in packs
            if (not pack["is_treatment"]) and float(pack["sign"]) == 1.0
        ]
        h2 = h2_contrasts(
            readout_a=float(treat_plus["readout"]["A"]),
            readout_b=float(treat_plus["readout"]["B"]),
            readout_c=float(treat_plus["readout"]["C"]),
            readout_d=float(treat_plus["readout"]["D"]),
            control_bc=[_readout_bc(pack) for pack in controls_plus],
            control_da=[_readout_da(pack) for pack in controls_plus],
        )
        treatment_bc.append(h2["control_relative_B_minus_C"])
        treatment_da.append(h2["control_relative_D_minus_A"])
        treatment_ca.append(h2["C_minus_A_secondary"])
        signed_shifts.append(treat_plus["signed_shift_B_minus_A"])
        treatment_tvd.append(float(treat_plus["tvd_vs_A"]["B"]))
        replay_cosines.append(
            float(treat_plus["scientific_replay"]["state_cosine_DA_onto_BA"])
        )
        replay_sign.append(
            1.0 if treat_plus["scientific_replay"]["readout_sign_agreement"] else 0.0
        )
        m_plus = _readout_bc(treat_plus)
        m_minus = _readout_bc(treat_minus)
        h3 = h3_odd_even(m_plus, m_minus)
        control_odds = []
        control_evens = []
        by_name: dict[str, dict[float, dict[str, Any]]] = {}
        for pack in packs:
            if pack["is_treatment"]:
                continue
            by_name.setdefault(str(pack["direction"]), {})[float(pack["sign"])] = pack
        family_controls: dict[str, list[dict[str, Any]]] = {}
        for signed in by_name.values():
            if 1.0 not in signed or -1.0 not in signed:
                continue
            decomp = h3_odd_even(_readout_bc(signed[1.0]), _readout_bc(signed[-1.0]))
            control_odds.append(decomp["odd"])
            control_evens.append(decomp["even"])
            family_controls.setdefault(str(signed[1.0]["family"]), []).append(
                signed[1.0]
            )
        feedback = control_relative_feedback(h3, control_odds, control_evens)
        odd_values.append(feedback["control_relative_odd"])
        even_values.append(feedback["control_relative_even"])
        for family, family_packs in family_controls.items():
            family_h2 = h2_contrasts(
                readout_a=float(treat_plus["readout"]["A"]),
                readout_b=float(treat_plus["readout"]["B"]),
                readout_c=float(treat_plus["readout"]["C"]),
                readout_d=float(treat_plus["readout"]["D"]),
                control_bc=[_readout_bc(pack) for pack in family_packs],
                control_da=[_readout_da(pack) for pack in family_packs],
            )
            family_h2_bc.setdefault(family, []).append(
                family_h2["control_relative_B_minus_C"]
            )
            family_h2_da.setdefault(family, []).append(
                family_h2["control_relative_D_minus_A"]
            )
            family_odds = []
            family_evens = []
            for pack in family_packs:
                signed = by_name[str(pack["direction"])]
                decomp = h3_odd_even(
                    _readout_bc(signed[1.0]), _readout_bc(signed[-1.0])
                )
                family_odds.append(decomp["odd"])
                family_evens.append(decomp["even"])
            family_feedback = control_relative_feedback(h3, family_odds, family_evens)
            family_h3_odd.setdefault(family, []).append(
                family_feedback["control_relative_odd"]
            )
            family_h3_even.setdefault(family, []).append(
                family_feedback["control_relative_even"]
            )
            family_tvds = [float(pack["tvd_vs_A"]["B"]) for pack in family_packs]
            family_mean_tvd = float(sum(family_tvds) / len(family_tvds))
            family_h1_tvd.setdefault(family, []).append(
                float(treat_plus["tvd_vs_A"]["B"]) - family_mean_tvd
            )
            family_h1_draws.setdefault(family, []).append(
                draw_level_contrasts(float(treat_plus["tvd_vs_A"]["B"]), family_tvds)
            )
            family_cosines = []
            for pack in family_packs:
                shift = np.asarray(pack["signed_shift_B_minus_A"], dtype=np.float64)
                if shift.shape == pattern.shape:
                    family_cosines.append(pattern_cosine(shift, pattern))
                else:
                    family_cosines.append(0.0)
            family_prompt_cosines.setdefault(family, []).append(
                float(np.mean(family_cosines)) if family_cosines else 0.0
            )
        iso = [
            pack
            for pack in packs
            if pack["family"] == "isotropic" and float(pack["sign"]) == 1.0
        ]
        if iso:
            isotropic_tvd.append(
                float(sum(pack["tvd_vs_A"]["B"] for pack in iso) / len(iso))
            )
        family_draws: dict[str, dict[str, list[float]]] = {}
        for pack in controls_plus:
            family_draws.setdefault(str(pack["family"]), {"bc": [], "da": []})
            family_draws[str(pack["family"])]["bc"].append(_readout_bc(pack))
            family_draws[str(pack["family"])]["da"].append(_readout_da(pack))
        draw_reports[str(row["record_id"])] = {
            family: {
                "B_minus_C": draw_level_contrasts(_readout_bc(treat_plus), draws["bc"]),
                "D_minus_A": draw_level_contrasts(_readout_da(treat_plus), draws["da"]),
                "H1_TVD": draw_level_contrasts(
                    float(treat_plus["tvd_vs_A"]["B"]),
                    [
                        float(pack["tvd_vs_A"]["B"])
                        for pack in controls_plus
                        if str(pack["family"]) == family
                    ],
                ),
            }
            for family, draws in family_draws.items()
        }
    isotropic_mean = (
        float(sum(isotropic_tvd) / len(isotropic_tvd)) if isotropic_tvd else 0.0
    )
    natural = h1_natural_correspondence(signed_shifts, root=root)
    return {
        "ok": True,
        "h1_treatment_tvd": aggregate_topic_contrast(treatment_tvd, topics),
        "h1_family_control_relative_tvd": {
            family: aggregate_topic_contrast(values, topics)
            for family, values in family_h1_tvd.items()
        },
        "h1_family_tvd_draws": family_h1_draws,
        "h1_natural_correspondence": {
            **natural,
            "topic_uncertainty": aggregate_topic_contrast(
                natural["prompt_cosines"], topics
            ),
            "family_correspondence": {
                family: {
                    "mean_cosine": float(np.mean(values)),
                    "topic_uncertainty": aggregate_topic_contrast(values, topics),
                    "treatment_minus_family": aggregate_topic_contrast(
                        [
                            float(treat) - float(family_value)
                            for treat, family_value in zip(
                                natural["prompt_cosines"], values, strict=True
                            )
                        ],
                        topics,
                    ),
                }
                for family, values in family_prompt_cosines.items()
            },
        },
        "h2_outcome": "iteration_2_independent_readout",
        "h2_B_minus_C": aggregate_topic_contrast(treatment_bc, topics),
        "h2_D_minus_A": aggregate_topic_contrast(treatment_da, topics),
        "h2_C_minus_A_secondary": aggregate_topic_contrast(treatment_ca, topics),
        "h2_family_B_minus_C": {
            family: aggregate_topic_contrast(values, topics)
            for family, values in family_h2_bc.items()
        },
        "h2_family_D_minus_A": {
            family: aggregate_topic_contrast(values, topics)
            for family, values in family_h2_da.items()
        },
        "h3_odd_control_relative": aggregate_topic_contrast(odd_values, topics),
        "h3_even_control_relative": aggregate_topic_contrast(even_values, topics),
        "h3_family_odd": {
            family: aggregate_topic_contrast(values, topics)
            for family, values in family_h3_odd.items()
        },
        "h3_family_even": {
            family: aggregate_topic_contrast(values, topics)
            for family, values in family_h3_even.items()
        },
        "isotropic_instrument": classify_isotropic_sensitivity(isotropic_mean),
        "draw_level": draw_reports,
        "scientific_replay": {
            "mean_treatment_state_cosine_DA_onto_BA": float(np.mean(replay_cosines)),
            "mean_treatment_readout_sign_agreement": float(np.mean(replay_sign)),
            "mechanical_integrity_required": True,
            "confirmatory_replay_pass_claimed": False,
        },
        "competing_explanations": {
            "mechanical_replay_integrity_required": True,
            "scientific_replay_is_not_mechanical_integrity": True,
            "isotropic_instrument_insensitivity_threshold_tvd": 0.02,
            "control_families": [
                "isotropic",
                "covariance_shaped_discovery_only",
                "lexical_control_desperation",
                "lexical_control_relaxation",
                "non_affective_semantic",
                "discriminant",
            ],
            "notes": [
                (
                    "H1 routing effects are interpreted against matched "
                    "control families and the locked natural-correspondence "
                    "pattern."
                ),
                (
                    "H2 B-minus-C and D-minus-A are distinguished from the "
                    "secondary C-minus-A contrast."
                ),
                (
                    "H3 odd effects are directional representation feedback; "
                    "even effects capture sign-symmetric change."
                ),
                (
                    "Negative or nonsignificant exploratory results remain "
                    "archived and do not authorize redesign."
                ),
            ],
            "confirmatory_claims": False,
        },
        "confirmatory_significance_claimed": False,
        "tail_rank_claimed": False,
        "exploratory_only": True,
    }
