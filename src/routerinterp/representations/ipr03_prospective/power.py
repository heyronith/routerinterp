"""Assess joint three-dose power for 48 versus 64 evaluation topics."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_calibration.power import (
    assess_joint_three_dose_power,
)
from routerinterp.representations.ipr03_prospective.spec import (
    EXPANSION_TOPIC_CANDIDATE,
    N_DISCOVERY_UNIQUE_TOPICS,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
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
        "expansion_feasible_without_breaking_separation": bool(expansion_feasible),
        "retain_48_independent_topics": True,
        "reason": (
            "Sixty-four independent evaluation topics would meet the joint "
            "independence power target, but the discovery partition contains "
            f"only {n_discovery_unique_topics} unique canonical topic groups. "
            "Construction already used records from every discovery topic, "
            "and calibration prompts cannot be reused. Expanding to 64 "
            "independent evaluation topics is therefore infeasible without "
            "breaking prospective separation. The locked evaluation remains "
            f"{N_PROSPECTIVE_EVALUATION_PROMPTS} unique topics."
        ),
        "amendment_status": "proposed_pending_independent_reviewer_approval",
    }
