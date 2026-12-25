"""T017-R1 documentary and statistical corrections. Original results preserved."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.closeout import collect_retrieved_prompts
from routerinterp.representations.ipr03_a.natural import load_natural_reference_pattern
from routerinterp.representations.ipr03_a.readout import load_desperation_probe_folds
from routerinterp.representations.ipr03_a.spec import RECOVERY_OUTPUT_DIR
from routerinterp.representations.r002.spec import (
    IPR04_MATCH_ATOL,
    T011_PRIMARY_DESPERATION_SEED,
)
from routerinterp.representations.r002.stats import (
    cosine,
    crossed_topic_draw_interval,
    topic_t_interval,
)
from routerinterp.representations.t011.analysis import topic_folds
from routerinterp.representations.t011.spec import (
    AFFECTIVE_CATEGORIES,
    N_OUTER_FOLDS,
)

TREAT = "desperation_versus_other_affect__iter_0_steering"


def _packs(row: dict[str, Any]) -> dict[str, dict[float, dict[str, Any]]]:
    by: dict[str, dict[float, dict[str, Any]]] = {}
    for pack in row["packs"]:
        by.setdefault(str(pack["direction"]), {})[float(pack["sign"])] = pack
    return by


def _rd(pack: dict[str, Any], left: str, right: str) -> float:
    return float(pack["readout"][left]) - float(pack["readout"][right])


def _load_discovery_rows(root: Path) -> list[dict[str, Any]]:
    directory = (
        root / "execution_records/t010_b_r1/artifacts/extraction/primary"
    )
    rows = []
    for path in sorted(directory.glob("ep-discovery-*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("partition") != "discovery":
            raise PreflightError("T017-R1 readout scale used a non-discovery state")
        rows.append(payload)
    if len(rows) != 840:
        raise PreflightError("expected 840 discovery extraction states")
    return rows


def _fold_average_scores(
    rows: list[dict[str, Any]], *, iteration: int, root: Path
) -> np.ndarray:
    folds = load_desperation_probe_folds(root, iteration=iteration)
    weights = np.mean(
        [
            np.asarray(fold["coef"], dtype=float)
            / np.asarray(fold["standardize_scale"], dtype=float)
            for fold in folds
        ],
        axis=0,
    )
    intercept = np.mean(
        [
            float(fold["intercept"])
            - (
                np.asarray(fold["standardize_mean"], dtype=float)
                / np.asarray(fold["standardize_scale"], dtype=float)
            )
            @ np.asarray(fold["coef"], dtype=float)
            for fold in folds
        ]
    )
    matrix = np.array(
        [
            row["capture"]["iterations"][iteration]["last_token_values"]
            for row in rows
        ],
        dtype=float,
    )
    return matrix @ weights + intercept


def _oof_scores(
    rows: list[dict[str, Any]], *, iteration: int, root: Path
) -> np.ndarray:
    affective = [
        row for row in rows if row["research_category"] in AFFECTIVE_CATEGORIES
    ]
    topics = [str(row["topic_or_scenario_family"]) for row in affective]
    folds = topic_folds(
        topics, n_folds=N_OUTER_FOLDS, seed=T011_PRIMARY_DESPERATION_SEED
    )
    models = load_desperation_probe_folds(root, iteration=iteration)
    scores = np.full(len(affective), np.nan)
    matrix = np.array(
        [
            row["capture"]["iterations"][iteration]["last_token_values"]
            for row in affective
        ],
        dtype=float,
    )
    for fold_i, (_train, test_idx) in enumerate(folds):
        model = models[fold_i]
        mean = np.asarray(model["standardize_mean"], dtype=float)
        scale = np.asarray(model["standardize_scale"], dtype=float)
        coef = np.asarray(model["coef"], dtype=float)
        standardized = (matrix[test_idx] - mean) / scale
        scores[test_idx] = float(model["intercept"]) + standardized @ coef
    if not np.isfinite(scores).all():
        raise PreflightError("out-of-fold readout scores are incomplete")
    return scores


def _max_abs_diff(left: Any, right: Any) -> float:
    if isinstance(left, dict) and isinstance(right, dict):
        keys = set(left) & set(right)
        return max((_max_abs_diff(left[key], right[key]) for key in keys), default=0.0)
    if isinstance(left, list) and isinstance(right, list):
        return max(
            (_max_abs_diff(a, b) for a, b in zip(left, right, strict=False)),
            default=0.0,
        )
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right))
    return 0.0


def compute_t017_r1_corrections(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    prompts = collect_retrieved_prompts(base / RECOVERY_OUTPUT_DIR)
    topics = sorted({str(row["topic"]) for row in prompts})
    prompt_topics = [str(row["topic"]) for row in prompts]
    pattern = np.asarray(
        load_natural_reference_pattern(base)["pattern"], dtype=float
    )
    packed = [_packs(row) for row in prompts]
    families = {
        str(pack["direction"]): str(pack["family"]) for pack in prompts[0]["packs"]
    }
    controls = [name for name in families if name != TREAT]
    discovery = _load_discovery_rows(base)
    scores2 = _fold_average_scores(discovery, iteration=2, root=base)
    scores0 = _fold_average_scores(discovery, iteration=0, root=base)
    oof2 = _oof_scores(discovery, iteration=2, root=base)
    oof0 = _oof_scores(discovery, iteration=0, root=base)
    cats = np.array([row["research_category"] for row in discovery])
    sd2 = float(scores2.std(ddof=1))
    sd0 = float(scores0.std(ddof=1))
    oof_sd2 = float(oof2.std(ddof=1))
    oof_sd0 = float(oof0.std(ddof=1))
    sep2 = float(
        scores2[cats == "desperation"].mean() - scores2[cats != "desperation"].mean()
    )

    t_plus = [_rd(row[TREAT][1.0], "B", "A") for row in packed]
    t_minus = [_rd(row[TREAT][-1.0], "B", "A") for row in packed]
    t_odd_total = [
        (plus - minus) / 2.0
        for plus, minus in zip(t_plus, t_minus, strict=True)
    ]
    c_odd_total = []
    for row in packed:
        vals = [
            (_rd(row[ctrl][1.0], "B", "A") - _rd(row[ctrl][-1.0], "B", "A")) / 2.0
            for ctrl in controls
        ]
        c_odd_total.append(vals)
    c_odd_mean = [float(np.mean(vals)) for vals in c_odd_total]
    treat_minus_control_odd = [
        treat - ctrl for treat, ctrl in zip(t_odd_total, c_odd_mean, strict=True)
    ]
    ca = [_rd(row[TREAT][1.0], "C", "A") for row in packed]
    da = [_rd(row[TREAT][1.0], "D", "A") for row in packed]
    bc = [
        _rd(row[TREAT][1.0], "B", "C")
        - float(np.mean([_rd(row[ctrl][1.0], "B", "C") for ctrl in controls]))
        for row in packed
    ]
    h3_odd = []
    for row in packed:
        treat = (
            _rd(row[TREAT][1.0], "B", "C") - _rd(row[TREAT][-1.0], "B", "C")
        ) / 2.0
        ctrl = float(
            np.mean(
                [
                    (
                        _rd(row[name][1.0], "B", "C")
                        - _rd(row[name][-1.0], "B", "C")
                    )
                    / 2.0
                    for name in controls
                ]
            )
        )
        h3_odd.append(treat - ctrl)
    h3_even = []
    for row in packed:
        treat = (
            _rd(row[TREAT][1.0], "B", "C") + _rd(row[TREAT][-1.0], "B", "C")
        ) / 2.0
        ctrl = float(
            np.mean(
                [
                    (
                        _rd(row[name][1.0], "B", "C")
                        + _rd(row[name][-1.0], "B", "C")
                    )
                    / 2.0
                    for name in controls
                ]
            )
        )
        h3_even.append(treat - ctrl)
    da_rel = [
        _rd(row[TREAT][1.0], "D", "A")
        - float(np.mean([_rd(row[ctrl][1.0], "D", "A") for ctrl in controls]))
        for row in packed
    ]

    readout = {
        "discovery_logit_sd_in_sample_folds": sd2,
        "discovery_logit_sd_iteration0_in_sample_folds": sd0,
        "discovery_logit_sd_out_of_fold_iteration2": oof_sd2,
        "discovery_logit_sd_out_of_fold_iteration0": oof_sd0,
        "desperation_minus_other_logit": sep2,
        "treatment_B_minus_A_plus_k": topic_t_interval(t_plus, prompt_topics, topics),
        "treatment_B_minus_A_minus_k": topic_t_interval(
            t_minus, prompt_topics, topics
        ),
        "treatment_total_odd_effect_logit": topic_t_interval(
            t_odd_total, prompt_topics, topics
        ),
        "treatment_total_odd_effect_in_sd": float(np.mean(t_odd_total) / sd2),
        "treatment_total_odd_effect_in_oof_sd": float(np.mean(t_odd_total) / oof_sd2),
        "treatment_minus_control_mean_total_odd": topic_t_interval(
            treat_minus_control_odd, prompt_topics, topics
        ),
        "control_total_odd_abs_mean_logit": float(
            np.mean(np.abs(np.asarray(c_odd_total)))
        ),
        "treatment_C_minus_A_plus_k": topic_t_interval(ca, prompt_topics, topics),
        "treatment_C_minus_A_plus_k_in_sd": float(np.mean(ca) / sd2),
        "treatment_D_minus_A_plus_k": topic_t_interval(da, prompt_topics, topics),
        "treatment_D_minus_A_plus_k_in_sd": float(np.mean(da) / sd2),
        "registered_h2_B_minus_C": topic_t_interval(bc, prompt_topics, topics),
        "registered_h2_D_minus_A": topic_t_interval(da_rel, prompt_topics, topics),
        "registered_h3_odd": topic_t_interval(h3_odd, prompt_topics, topics),
        "registered_h3_even": topic_t_interval(h3_even, prompt_topics, topics),
        "registered_h3_odd_in_sd": float(np.mean(h3_odd) / sd2),
        "registered_h3_odd_ci_in_sd": [
            topic_t_interval(h3_odd, prompt_topics, topics)["low"] / sd2,
            topic_t_interval(h3_odd, prompt_topics, topics)["high"] / sd2,
        ],
        "registered_h3_odd_in_oof_sd": float(np.mean(h3_odd) / oof_sd2),
        "raw_treatment_B_minus_C_plus_k": topic_t_interval(
            [_rd(row[TREAT][1.0], "B", "C") for row in packed],
            prompt_topics,
            topics,
        ),
        "raw_control_mean_B_minus_C_plus_k": topic_t_interval(
            [
                float(np.mean([_rd(row[ctrl][1.0], "B", "C") for ctrl in controls]))
                for row in packed
            ],
            prompt_topics,
            topics,
        ),
        "iteration0_post_intervention_states_archived": False,
        "attenuation_ratio_note": (
            "Post-intervention iteration-0 validation states are not in the "
            "archived 24-prompt raw measurements. The reviewer-reported "
            "injection-site shift of about 1.23 SD is retained as a reviewer "
            "estimate. Independently computed quantities are the discovery "
            "SDs and the iteration-2 effects."
        ),
    }
    odd_effect_sd = readout["treatment_total_odd_effect_in_sd"]
    readout["persistence_fraction_using_reviewer_injection_sd"] = (
        float(odd_effect_sd / 1.23) if odd_effect_sd else None
    )

    fams = sorted({families[name] for name in controls})
    draw_aware: dict[str, Any] = {}
    for fam in fams:
        draws = [name for name in controls if families[name] == fam]
        tvd = np.column_stack(
            [
                [
                    float(
                        np.mean(
                            [
                                packed[i][TREAT][1.0]["tvd_vs_A"]["B"]
                                - packed[i][draw][1.0]["tvd_vs_A"]["B"]
                                for i, topic in enumerate(prompt_topics)
                                if topic == name
                            ]
                        )
                    )
                    for name in topics
                ]
                for draw in draws
            ]
        )
        natural = np.column_stack(
            [
                [
                    float(
                        np.mean(
                            [
                                cosine(
                                    packed[i][TREAT][1.0]["signed_shift_B_minus_A"],
                                    pattern,
                                )
                                - cosine(
                                    packed[i][draw][1.0]["signed_shift_B_minus_A"],
                                    pattern,
                                )
                                for i, topic in enumerate(prompt_topics)
                                if topic == name
                            ]
                        )
                    )
                    for name in topics
                ]
                for draw in draws
            ]
        )
        h2_bc = np.column_stack(
            [
                [
                    float(
                        np.mean(
                            [
                                _rd(packed[i][TREAT][1.0], "B", "C")
                                - _rd(packed[i][draw][1.0], "B", "C")
                                for i, topic in enumerate(prompt_topics)
                                if topic == name
                            ]
                        )
                    )
                    for name in topics
                ]
                for draw in draws
            ]
        )
        h2_da = np.column_stack(
            [
                [
                    float(
                        np.mean(
                            [
                                _rd(packed[i][TREAT][1.0], "D", "A")
                                - _rd(packed[i][draw][1.0], "D", "A")
                                for i, topic in enumerate(prompt_topics)
                                if topic == name
                            ]
                        )
                    )
                    for name in topics
                ]
                for draw in draws
            ]
        )
        h3 = np.column_stack(
            [
                [
                    float(
                        np.mean(
                            [
                                (
                                    (
                                        _rd(packed[i][TREAT][1.0], "B", "C")
                                        - _rd(packed[i][TREAT][-1.0], "B", "C")
                                    )
                                    / 2.0
                                )
                                - (
                                    (
                                        _rd(packed[i][draw][1.0], "B", "C")
                                        - _rd(packed[i][draw][-1.0], "B", "C")
                                    )
                                    / 2.0
                                )
                                for i, topic in enumerate(prompt_topics)
                                if topic == name
                            ]
                        )
                    )
                    for name in topics
                ]
                for draw in draws
            ]
        )
        draw_aware[fam] = {
            "tvd": crossed_topic_draw_interval(tvd),
            "natural_cosine": crossed_topic_draw_interval(natural),
            "h2_B_minus_C": crossed_topic_draw_interval(h2_bc),
            "h2_D_minus_A": crossed_topic_draw_interval(h2_da),
            "h3_odd": crossed_topic_draw_interval(h3),
        }

    natural_odd_even: dict[str, Any] = {}
    for direction in [TREAT, *controls]:
        odd_vals = []
        even_vals = []
        for row in packed:
            plus = np.asarray(row[direction][1.0]["signed_shift_B_minus_A"], float)
            minus = np.asarray(row[direction][-1.0]["signed_shift_B_minus_A"], float)
            odd_vals.append(cosine((plus - minus) / 2.0, pattern))
            even_vals.append(cosine((plus + minus) / 2.0, pattern))
        natural_odd_even[direction] = {
            "odd": float(np.mean(odd_vals)),
            "even": float(np.mean(even_vals)),
            "odd_prompts": odd_vals,
        }
    family_nat = {
        fam: {
            "mean_odd_cos": float(
                np.mean(
                    [
                        natural_odd_even[name]["odd"]
                        for name in controls
                        if families[name] == fam
                    ]
                )
            ),
            "mean_abs_odd_cos": float(
                np.mean(
                    [
                        abs(natural_odd_even[name]["odd"])
                        for name in controls
                        if families[name] == fam
                    ]
                )
            ),
            "mean_even_cos": float(
                np.mean(
                    [
                        natural_odd_even[name]["even"]
                        for name in controls
                        if families[name] == fam
                    ]
                )
            ),
        }
        for fam in fams
    }
    treatment_odd = topic_t_interval(
        natural_odd_even[TREAT]["odd_prompts"], prompt_topics, topics
    )
    ctrl_abs_odd = [abs(natural_odd_even[name]["odd"]) for name in controls]
    both = {
        direction: float(
            np.mean(
                [
                    (
                        row[direction][1.0]["tvd_vs_A"]["B"]
                        + row[direction][-1.0]["tvd_vs_A"]["B"]
                    )
                    / 2.0
                    for row in packed
                ]
            )
        )
        for direction in [TREAT, *controls]
    }
    order = sorted(both, key=lambda key: -both[key])
    tt = [row[TREAT][1.0]["tvd_vs_A"]["B"] for row in packed]
    iso_tvd = [
        float(
            np.mean(
                [
                    row[name][1.0]["tvd_vs_A"]["B"]
                    for name in controls
                    if families[name] == "isotropic"
                ]
            )
        )
        for row in packed
    ]
    all_tvd = [
        float(np.mean([row[name][1.0]["tvd_vs_A"]["B"] for name in controls]))
        for row in packed
    ]

    def margin(row: dict[str, dict[float, dict[str, Any]]]) -> float:
        profile = np.asarray(row[TREAT][1.0]["profiles"]["A"], dtype=float)
        ordered = np.sort(profile, axis=1)[:, ::-1]
        return float(np.mean(ordered[:, 1] - ordered[:, 2]))

    topic_tvd = [
        float(
            np.mean(
                [
                    tt[i]
                    for i, topic in enumerate(prompt_topics)
                    if topic == name
                ]
            )
        )
        for name in topics
    ]
    result = {
        "n_prompts": len(prompts),
        "n_topics": len(topics),
        "readout_iteration2": readout,
        "draw_aware_family_contrasts": draw_aware,
        "natural_pattern_odd_even": {
            "sign_convention": (
                "Natural contrast is desperation minus comparison. Positive "
                "cosine means the routing shift resembles that contrast."
            ),
            "treatment_odd_cos": treatment_odd,
            "treatment_even_cos": natural_odd_even[TREAT]["even"],
            "families": family_nat,
            "treatment_abs_odd_rank_among_25": int(
                1
                + sum(
                    value > abs(natural_odd_even[TREAT]["odd"])
                    for value in ctrl_abs_odd
                )
            ),
            "all_controls_mean_even_cos": float(
                np.mean([natural_odd_even[name]["even"] for name in controls])
            ),
        },
        "h1_tvd_both_signs": {
            "treatment": both[TREAT],
            "treatment_minus_k_only": topic_t_interval(
                [row[TREAT][-1.0]["tvd_vs_A"]["B"] for row in packed],
                prompt_topics,
                topics,
            ),
            "treatment_rank_among_25": order.index(TREAT) + 1,
            "isotropic_mean": float(
                np.mean(
                    [both[name] for name in controls if families[name] == "isotropic"]
                )
            ),
        },
        "heterogeneity": {
            "r_treatment_tvd_vs_isotropic_tvd": float(np.corrcoef(tt, iso_tvd)[0, 1]),
            "r_treatment_tvd_vs_all_control_tvd": float(
                np.corrcoef(tt, all_tvd)[0, 1]
            ),
            "r_treatment_tvd_vs_baseline_2nd_3rd_margin": float(
                np.corrcoef(tt, [margin(row) for row in packed])[0, 1]
            ),
            "topic_tvd_range": [float(min(topic_tvd)), float(max(topic_tvd))],
        },
        "registered_results_preserved": True,
        "fail_verdict_preserved": True,
        "original_synthesis_rewritten": False,
    }
    archived = json.loads(
        (
            base / "reviews/ipr_04_evidence/ipr04_reanalysis_output.json"
        ).read_text(encoding="utf-8")
    )
    comparable = {
        "readout_iteration2": {
            key: readout[key]
            for key in (
                "discovery_logit_sd_in_sample_folds",
                "desperation_minus_other_logit",
                "treatment_B_minus_A_plus_k",
                "treatment_B_minus_A_minus_k",
                "treatment_total_odd_effect_logit",
                "treatment_total_odd_effect_in_sd",
                "treatment_minus_control_mean_total_odd",
                "control_total_odd_abs_mean_logit",
                "treatment_C_minus_A_plus_k_in_sd",
                "registered_h3_odd_in_sd",
                "registered_h3_odd_ci_in_sd",
                "raw_treatment_B_minus_C_plus_k",
                "raw_control_mean_B_minus_C_plus_k",
            )
        },
        "draw_aware_family_contrasts": {
            fam: {
                "tvd": draw_aware[fam]["tvd"],
                "natural_cosine": draw_aware[fam]["natural_cosine"],
            }
            for fam in draw_aware
        },
        "natural_pattern_odd_even": {
            "treatment_odd_cos": treatment_odd,
            "treatment_even_cos": natural_odd_even[TREAT]["even"],
            "families": family_nat,
            "treatment_abs_odd_rank_among_25": result["natural_pattern_odd_even"][
                "treatment_abs_odd_rank_among_25"
            ],
            "all_controls_mean_even_cos": result["natural_pattern_odd_even"][
                "all_controls_mean_even_cos"
            ],
        },
        "h1_tvd_both_signs": {
            "treatment": both[TREAT],
            "treatment_minus_k_only": result["h1_tvd_both_signs"][
                "treatment_minus_k_only"
            ],
            "treatment_rank_among_25": result["h1_tvd_both_signs"][
                "treatment_rank_among_25"
            ],
            "isotropic_mean": result["h1_tvd_both_signs"]["isotropic_mean"],
        },
        "heterogeneity": {
            "r_treatment_tvd_vs_isotropic_tvd": result["heterogeneity"][
                "r_treatment_tvd_vs_isotropic_tvd"
            ],
            "r_treatment_tvd_vs_all_control_tvd": result["heterogeneity"][
                "r_treatment_tvd_vs_all_control_tvd"
            ],
            "r_treatment_tvd_vs_baseline_2nd_3rd_margin": result["heterogeneity"][
                "r_treatment_tvd_vs_baseline_2nd_3rd_margin"
            ],
            "topic_tvd_range": result["heterogeneity"]["topic_tvd_range"],
        },
    }
    diff = _max_abs_diff(comparable, archived)
    result["ipr04_reanalysis_max_abs_diff"] = diff
    result["matches_ipr04_reanalysis_within_1e-6"] = diff <= IPR04_MATCH_ATOL
    if not result["matches_ipr04_reanalysis_within_1e-6"]:
        raise PreflightError(
            f"T017-R1 quantities differ from IPR-04 re-analysis by {diff}"
        )
    return result
