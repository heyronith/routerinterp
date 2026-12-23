"""Joint three-dose power accounting for topic dependence."""

from __future__ import annotations

import math
from typing import Any

from routerinterp.representations.ipr03_calibration.spec import (
    ALPHA,
    N_REGISTERED_DOSES,
    PLANNING_PAIRED_MEAN,
    PLANNING_PAIRED_SD,
    TARGET_POWER,
)
from routerinterp.representations.ipr03_r4.engineering_model import student_t_critical


def _approx_power(n_eff: int, mean: float, sd: float) -> dict[str, float]:
    if n_eff < 2:
        return {
            "n_eff": float(n_eff),
            "approx_power": 0.0,
            "critical_value": float("nan"),
            "standard_error": float("nan"),
        }
    se = float(sd) / math.sqrt(n_eff)
    critical = student_t_critical(n_eff)
    z = critical - float(mean) / se
    power = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {
        "n_eff": float(n_eff),
        "critical_value": critical,
        "standard_error": se,
        "approx_power": float(power),
        "approx_mde_80": float((critical + 0.841621233572914) * se),
    }


def assess_joint_three_dose_power(
    *,
    n_prompts: int,
    n_topics: int,
) -> dict[str, Any]:
    prompt_power = _approx_power(
        int(n_prompts), PLANNING_PAIRED_MEAN, PLANNING_PAIRED_SD
    )
    topic_power = _approx_power(
        int(n_topics), PLANNING_PAIRED_MEAN, PLANNING_PAIRED_SD
    )
    per_dose = float(topic_power["approx_power"])
    joint_independent = float(per_dose ** N_REGISTERED_DOSES)
    joint_correlated = per_dose
    return {
        "ok": True,
        "alpha": ALPHA,
        "unit_prompt": "prompt",
        "unit_topic": "topic_cluster",
        "n_prompts": int(n_prompts),
        "n_topics": int(n_topics),
        "conservative_effective_n": int(n_topics),
        "planning_sd": PLANNING_PAIRED_SD,
        "planning_mean": PLANNING_PAIRED_MEAN,
        "target_power": TARGET_POWER,
        "prompt_level_power": prompt_power,
        "topic_clustered_power": topic_power,
        "joint_three_dose_independent": joint_independent,
        "joint_three_dose_perfectly_correlated": joint_correlated,
        "joint_power_meets_target_under_independence": bool(
            joint_independent >= TARGET_POWER
        ),
        "joint_power_meets_target_under_perfect_correlation": bool(
            joint_correlated >= TARGET_POWER
        ),
        "inference_rule": (
            "Intersection-union over the three selected doses, with "
            "topic-clustered prompt inference. Family-wise type I error "
            "remains at most alpha."
        ),
        "note": (
            "Topic-clustered power uses n_topics as a conservative effective "
            "sample size. Prospective evaluation remains locked."
        ),
    }
