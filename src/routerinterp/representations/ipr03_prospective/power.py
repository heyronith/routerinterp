"""Dose-specific scenario power for the preregistered success gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prospective.dominance import (
    evaluate_dominance_gate,
)
from routerinterp.representations.ipr03_prospective.spec import (
    ALPHA,
    FROZEN_DOSES,
    HISTORICAL_OLD_DIRECTION_DOMINANCE,
    MIN_SUPPORTING_PROMPTS,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    PLANNING_PAIRED_SD,
    TARGET_POWER,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    paired_prompt_comparison,
)

SCENARIO_SEED = 20261223
N_MONTE_CARLO = 400
FLIP_FREQUENCIES = (6, 8, 12, 24)
LOW_DOSE_FLIP_EFFECT = 0.040
HIGH_DOSE_FLIP_EFFECT = 0.080


def historical_old_direction_measurements(
    root: Path | None = None,
) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    payload = json.loads(
        (root / HISTORICAL_OLD_DIRECTION_DOMINANCE).read_text(encoding="utf-8")
    )
    rows = []
    for row in payload["doses"]:
        effects = [float(x) for x in row["prompt_B_minus_C"]]
        rows.append(
            {
                "dose": float(row["dose"]),
                "n_prompts": len(effects),
                "n_nonzero_B_minus_C": sum(1 for x in effects if x != 0.0),
                "n_positive_B_minus_C": sum(1 for x in effects if x > 0.0),
                "mean_B_minus_C": float(row["mean_B_minus_C"]),
                "dominant_share_of_sum": row.get("dominant_share_of_sum"),
            }
        )
    return {
        "direction_kind": payload.get("direction_kind"),
        "direction_is_local_routing_jacobian": False,
        "source": HISTORICAL_OLD_DIRECTION_DOMINANCE,
        "doses": rows,
        "note": (
            "These measurements used the historical expert-targeted direction "
            "on eight engineering prompts. They are not measurements of the "
            "frozen Jacobian direction and are not evaluation outcomes."
        ),
    }


def _simulate_dose(
    *,
    n_prompts: int,
    n_flips: int,
    flip_effect: float,
    rng: np.random.Generator,
) -> dict[str, bool]:
    treatment = np.zeros(n_prompts, dtype=np.float64)
    control = rng.normal(0.0, PLANNING_PAIRED_SD, size=(n_prompts, 32))
    if n_flips:
        chosen = rng.choice(n_prompts, size=n_flips, replace=False)
        treatment[chosen] = flip_effect + rng.normal(
            0.0, PLANNING_PAIRED_SD, size=n_flips
        )
    paired = paired_prompt_comparison(
        [float(x) for x in treatment],
        [[float(v) for v in row] for row in control],
    )
    differences = [float(row["paired_difference"]) for row in paired["prompts"]]
    lower = paired["ci95"][0]
    superiority = lower is not None and float(lower) > 0.0
    dominance = evaluate_dominance_gate(
        treatment_effects=[float(x) for x in treatment],
        paired_differences=differences,
    )
    directional = float(np.mean(treatment)) > 0.0
    return {
        "superiority": bool(superiority),
        "dominance": bool(dominance["ok"]),
        "support": bool(
            dominance["n_supporting_prompts"] >= MIN_SUPPORTING_PROMPTS
        ),
        "directional": directional,
        "all_success_gates": bool(superiority and dominance["ok"] and directional),
    }


def _scenario_row(
    *,
    dose: float,
    n_flips: int,
    flip_effect: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    counts = {
        "superiority": 0,
        "dominance": 0,
        "support": 0,
        "directional": 0,
        "all_success_gates": 0,
    }
    for _ in range(N_MONTE_CARLO):
        outcome = _simulate_dose(
            n_prompts=N_PROSPECTIVE_EVALUATION_PROMPTS,
            n_flips=n_flips,
            flip_effect=flip_effect,
            rng=rng,
        )
        for key in counts:
            counts[key] += int(outcome[key])
    powers = {key: counts[key] / float(N_MONTE_CARLO) for key in counts}
    return {
        "dose": float(dose),
        "n_flips": int(n_flips),
        "flip_frequency": n_flips / float(N_PROSPECTIVE_EVALUATION_PROMPTS),
        "flip_effect": float(flip_effect),
        "n_monte_carlo": N_MONTE_CARLO,
        "gate_power": powers,
        "meets_target_for_all_success_gates": bool(
            powers["all_success_gates"] >= TARGET_POWER
        ),
        "assumption_status": "jacobian_direction_scenario_not_a_measurement",
    }


def assess_evaluation_power(
    *,
    n_evaluation_topics: int,
    expansion_feasible: bool,
    n_discovery_unique_topics: int = 60,
    root: Path | None = None,
) -> dict[str, Any]:
    historical = historical_old_direction_measurements(root)
    rng = np.random.Generator(np.random.PCG64(SCENARIO_SEED))
    scenarios = []
    for dose in FROZEN_DOSES:
        flip_effect = (
            LOW_DOSE_FLIP_EFFECT if float(dose) <= 0.60 else HIGH_DOSE_FLIP_EFFECT
        )
        for n_flips in FLIP_FREQUENCIES:
            scenarios.append(
                _scenario_row(
                    dose=float(dose),
                    n_flips=int(n_flips),
                    flip_effect=flip_effect,
                    rng=rng,
                )
            )
    low_dose = [row for row in scenarios if row["dose"] == 0.60]
    joint_independent = {}
    joint_correlated = {}
    for n_flips in FLIP_FREQUENCIES:
        per_dose = [
            row["gate_power"]["all_success_gates"]
            for row in scenarios
            if row["n_flips"] == n_flips
        ]
        joint_independent[str(n_flips)] = float(np.prod(per_dose))
        joint_correlated[str(n_flips)] = float(min(per_dose))
    return {
        "ok": True,
        "headline": "dose_specific_scenario_analyses",
        "superseded_headline_joint_power": True,
        "target_power": TARGET_POWER,
        "alpha": ALPHA,
        "n_evaluation_prompts": int(n_evaluation_topics),
        "n_discovery_unique_topics": int(n_discovery_unique_topics),
        "expansion_feasible_without_breaking_separation": bool(expansion_feasible),
        "retain_48_evaluation_prompts": True,
        "prompt_level_independence": True,
        "topic_level_independence_from_construction": False,
        "historical_old_direction": historical,
        "jacobian_direction_assumptions": {
            "status": "assumptions_not_measurements",
            "planning_sd": PLANNING_PAIRED_SD,
            "low_dose_flip_effect": LOW_DOSE_FLIP_EFFECT,
            "higher_dose_flip_effect": HIGH_DOSE_FLIP_EFFECT,
            "flip_counts": list(FLIP_FREQUENCIES),
            "minimum_supporting_prompts": MIN_SUPPORTING_PROMPTS,
            "note": (
                "Low-dose routing-flip frequencies are scenario assumptions "
                "motivated by sparse historical old-direction responses. They "
                "are not estimates of the frozen Jacobian direction."
            ),
        },
        "dose_scenarios": scenarios,
        "low_dose_scenarios": low_dose,
        "cross_dose_dependence": {
            "independent_joint_all_success_gates": joint_independent,
            "perfectly_correlated_joint_all_success_gates": joint_correlated,
            "note": (
                "Joint power is reported under independent and perfectly "
                "correlated cross-dose dependence for every registered "
                "success gate."
            ),
        },
        "success_gates": [
            "P2-F2 numerical fidelity",
            "A-D integrity",
            "P2-F1 paired superiority",
            "leave-one-prompt-out dominance",
            "six-prompt supporting-effect requirement",
        ],
        "inference_conditional_on_fixed_isotropic_ensemble": True,
        "amendment_status": "implemented_pending_independent_scientific_review",
        "reason": (
            "Power is reported as dose-specific scenario analyses rather than "
            "a single headline joint estimate. Historical old-direction "
            "measurements remain distinct from Jacobian-direction assumptions."
        ),
    }
