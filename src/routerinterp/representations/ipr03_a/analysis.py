"""Exploratory analysis of archived pilot packs. No confirmatory claims."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.estimands import (
    control_relative_feedback,
    h2_contrasts,
    h3_odd_even,
)
from routerinterp.representations.ipr03_a.routing import classify_isotropic_sensitivity
from routerinterp.representations.ipr03_a.stats import (
    aggregate_topic_contrast,
    draw_level_contrasts,
)


def analyze_prompt_packs(
    prompt_rows: list[dict[str, Any]],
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
    draw_reports: dict[str, Any] = {}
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
        control_bc = [
            float(pack["tvd_vs_A"]["B"]) - float(pack["tvd_vs_A"]["C"])
            for pack in controls_plus
        ]
        control_da = [
            float(pack["tvd_vs_A"]["D"]) for pack in controls_plus
        ]
        h2 = h2_contrasts(
            tvd_b=float(treat_plus["tvd_vs_A"]["B"]),
            tvd_c=float(treat_plus["tvd_vs_A"]["C"]),
            tvd_d=float(treat_plus["tvd_vs_A"]["D"]),
            tvd_a=0.0,
            control_bc=control_bc,
            control_da=control_da,
        )
        treatment_bc.append(h2["control_relative_B_minus_C"])
        treatment_da.append(h2["control_relative_D_minus_A"])
        treatment_ca.append(h2["C_minus_A_secondary"])
        m_plus = float(treat_plus["readout"]["B"]) - float(
            treat_plus["readout"]["C"]
        )
        m_minus = float(treat_minus["readout"]["B"]) - float(
            treat_minus["readout"]["C"]
        )
        h3 = h3_odd_even(m_plus, m_minus)
        control_odds = []
        control_evens = []
        by_name: dict[str, dict[float, dict[str, Any]]] = {}
        for pack in packs:
            if pack["is_treatment"]:
                continue
            by_name.setdefault(str(pack["direction"]), {})[float(pack["sign"])] = pack
        for signed in by_name.values():
            if 1.0 not in signed or -1.0 not in signed:
                continue
            plus = float(signed[1.0]["readout"]["B"]) - float(
                signed[1.0]["readout"]["C"]
            )
            minus = float(signed[-1.0]["readout"]["B"]) - float(
                signed[-1.0]["readout"]["C"]
            )
            decomp = h3_odd_even(plus, minus)
            control_odds.append(decomp["odd"])
            control_evens.append(decomp["even"])
        feedback = control_relative_feedback(h3, control_odds, control_evens)
        odd_values.append(feedback["control_relative_odd"])
        even_values.append(feedback["control_relative_even"])
        iso = [
            pack
            for pack in packs
            if pack["family"] == "isotropic" and float(pack["sign"]) == 1.0
        ]
        if iso:
            isotropic_tvd.append(
                float(sum(pack["tvd_vs_A"]["B"] for pack in iso) / len(iso))
            )
        family_draws: dict[str, list[float]] = {}
        for pack in controls_plus:
            family_draws.setdefault(str(pack["family"]), []).append(
                float(pack["tvd_vs_A"]["B"])
            )
        draw_reports[str(row["record_id"])] = {
            family: draw_level_contrasts(float(treat_plus["tvd_vs_A"]["B"]), draws)
            for family, draws in family_draws.items()
        }
    isotropic_mean = (
        float(sum(isotropic_tvd) / len(isotropic_tvd)) if isotropic_tvd else 0.0
    )
    return {
        "ok": True,
        "h2_B_minus_C": aggregate_topic_contrast(treatment_bc, topics),
        "h2_D_minus_A": aggregate_topic_contrast(treatment_da, topics),
        "h2_C_minus_A_secondary": aggregate_topic_contrast(treatment_ca, topics),
        "h3_odd_control_relative": aggregate_topic_contrast(odd_values, topics),
        "h3_even_control_relative": aggregate_topic_contrast(even_values, topics),
        "isotropic_instrument": classify_isotropic_sensitivity(isotropic_mean),
        "draw_level": draw_reports,
        "confirmatory_significance_claimed": False,
        "tail_rank_claimed": False,
        "exploratory_only": True,
    }
