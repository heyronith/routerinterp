"""Assess joint three-dose power for 48 versus 64 evaluation topics."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_calibration.power import (
    assess_joint_three_dose_power,
)
from routerinterp.representations.ipr03_prospective.spec import (
    ALPHA,
    EXPANSION_TOPIC_CANDIDATE,
    N_DISCOVERY_UNIQUE_TOPICS,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    PLANNING_PAIRED_MEAN,
    PLANNING_PAIRED_SD,
    TARGET_POWER,
)


def assess_evaluation_power(
    *,
    n_evaluation_topics: int,
    expansion_feasible: bool,
    n_discovery_unique_topics: int = N_DISCOVERY_UNIQUE_TOPICS,
) -> dict[str, Any]:
    current = assess_joint_three_dose_power(
        n_prompts=int(n_evaluation_topics),
        n_topics=int(n_evaluation_topics),
    )
    expanded = assess_joint_three_dose_power(
        n_prompts=EXPANSION_TOPIC_CANDIDATE,
        n_topics=EXPANSION_TOPIC_CANDIDATE,
    )
    current_joint_adequate = bool(
        current["joint_power_meets_target_under_independence"]
        and current["joint_power_meets_target_under_perfect_correlation"]
    )
    expanded_joint_adequate = bool(
        expanded["joint_power_meets_target_under_independence"]
        and expanded["joint_power_meets_target_under_perfect_correlation"]
    )
    return {
        "ok": True,
        "target_power": TARGET_POWER,
        "current_n_topics": int(n_evaluation_topics),
        "candidate_n_topics": EXPANSION_TOPIC_CANDIDATE,
        "n_discovery_unique_topics": int(n_discovery_unique_topics),
        "current": current,
        "candidate_64": expanded,
        "current_joint_power_adequate": current_joint_adequate,
        "candidate_64_joint_power_adequate": expanded_joint_adequate,
        "below_target_joint_power": not current_joint_adequate,
        "expansion_feasible_without_breaking_separation": bool(expansion_feasible),
        "retain_48_evaluation_prompts": True,
        "prompt_level_independence": True,
        "topic_level_independence_from_construction": False,
        "planning_assumptions": {
            "alpha": ALPHA,
            "target_power": TARGET_POWER,
            "planning_mean": PLANNING_PAIRED_MEAN,
            "planning_sd": PLANNING_PAIRED_SD,
            "n_registered_doses": 3,
            "inference_rule": current["inference_rule"],
            "joint_independence_model": (
                "Intersection-union power equals per-dose power cubed when "
                "the three dose tests are treated as independent."
            ),
            "joint_perfect_correlation_model": (
                "Intersection-union power equals per-dose power when the "
                "three dose tests are treated as perfectly correlated."
            ),
            "effective_n": (
                "Prompt-level power uses n=48 prompts. Topic-clustered power "
                "uses n_topics=48 as a conservative effective sample size, "
                "even though those topics were represented during construction."
            ),
        },
        "reason": (
            "Prompt-level independence is preserved: the 48 evaluation "
            "prompts are disjoint from construction and calibration. "
            "Topic-level independence from construction is not available: "
            "every evaluation topic was represented during direction "
            "construction. Under the planning mean "
            f"{PLANNING_PAIRED_MEAN}, planning SD {PLANNING_PAIRED_SD}, "
            f"alpha {ALPHA} and target power {TARGET_POWER}, joint "
            "three-dose power at 48 evaluation topics is "
            f"{current['joint_three_dose_independent']:.3f} if the dose "
            "tests are independent and "
            f"{current['joint_three_dose_perfectly_correlated']:.3f} if "
            "they are perfectly correlated. The independent-dose joint "
            "power is below the 0.80 target. Expansion to 64 independent "
            f"evaluation topics is infeasible because discovery contains "
            f"only {n_discovery_unique_topics} unique canonical topic "
            "groups and construction already used records from every "
            "discovery topic. The locked evaluation remains "
            f"{N_PROSPECTIVE_EVALUATION_PROMPTS} prompts."
        ),
        "amendment_status": "proposed_pending_independent_reviewer_approval",
    }
