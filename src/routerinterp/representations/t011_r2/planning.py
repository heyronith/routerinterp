"""Sample-size, runtime, and expenditure estimates for T011-R2 (planning only)."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.t011_r2.spec import (
    ACCEPTANCE_CRITERIA,
    EXPANDED_N_TOPICS,
    FULL_N_TOPICS,
    MEASURED_USD_PER_NARRATIVE,
    PILOT_N_TOPICS,
    PLANNING_COST_MULTIPLIER,
    PLANNING_FIXED_OVERHEAD_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    RECORDS_PER_TOPIC_PER_CATEGORY,
    TARGET_CATEGORIES,
    WALL_SECONDS_PER_NARRATIVE,
)


def n_records_for_topics(n_topics: int) -> int:
    return n_topics * len(TARGET_CATEGORIES) * RECORDS_PER_TOPIC_PER_CATEGORY


def estimate_tier(n_topics: int, *, n_sessions: int = 2) -> dict[str, Any]:
    """Estimate one paired design tier.

    ``n_sessions=2`` means each selected record is re-extracted once in session A
    and once in session B (original evidence is not re-billed).
    """
    n_records = n_records_for_topics(n_topics)
    n_extractions = n_records * n_sessions
    measured = MEASURED_USD_PER_NARRATIVE * n_extractions
    planning = measured * PLANNING_COST_MULTIPLIER + PLANNING_FIXED_OVERHEAD_USD
    wall = WALL_SECONDS_PER_NARRATIVE * n_extractions
    return {
        "n_topics": n_topics,
        "n_categories": len(TARGET_CATEGORIES),
        "records_per_topic_per_category": RECORDS_PER_TOPIC_PER_CATEGORY,
        "n_unique_records": n_records,
        "n_independent_sessions": n_sessions,
        "n_gpu_extractions": n_extractions,
        "estimated_wall_seconds": wall,
        "estimated_wall_minutes": wall / 60.0,
        "estimated_measured_usd_from_t010_b_r1_rate": measured,
        "planning_ceiling_usd_conservative": planning,
        "sessions": [PROPOSED_SESSION_A, PROPOSED_SESSION_B],
    }


def build_cost_runtime_plan() -> dict[str, Any]:
    return {
        "anchor": {
            "source": "execution_records/t010_b_r1 measured platform billing",
            "measured_usd_per_narrative": MEASURED_USD_PER_NARRATIVE,
            "wall_seconds_per_narrative": WALL_SECONDS_PER_NARRATIVE,
            "planning_cost_multiplier": PLANNING_COST_MULTIPLIER,
            "planning_fixed_overhead_usd": PLANNING_FIXED_OVERHEAD_USD,
        },
        "tiers": {
            "pilot_recommended": estimate_tier(PILOT_N_TOPICS),
            "expanded": estimate_tier(EXPANDED_N_TOPICS),
            "full_shared_topics": estimate_tier(FULL_N_TOPICS),
        },
        "this_task_budget_usd": 0.0,
        "gpu_execution_authorized_now": False,
        "note": (
            "Estimates are planning-only. No GPU jobs are launched by T011-R2. "
            "A future authorized execution task must freeze a tier and ceiling "
            "before launch."
        ),
    }


def metrics_and_acceptance() -> dict[str, Any]:
    from routerinterp.representations.t011_r2.spec import AGGREGATION_RULES

    return {
        "activation_reproducibility": [
            "paired_cosine_similarity_by_iteration",
            "paired_l2_distance_by_iteration",
            "median_and_topic_clustered_bootstrap_ci",
            "historical_versus_a_b_and_a_versus_b",
            "historical_discrepancy_stratified_by_original_session_and_category",
        ],
        "direction_reproducibility": [
            "identical_sample_direction_cosine_across_sessions",
            "distinguish_identical_sample_from_full_discovery_frozen_eoc",
        ],
        "projection_reproducibility": [
            "spearman_of_paired_projections_historical_a_b",
            "topic_clustered_bootstrap_with_pairs_together",
        ],
        "session_confound_check": [
            "topic_grouped_logistic_session_probe_on_balanced_paired_set",
            "upper_95pct_ci_le_0_60_for_pass",
            "insufficient_precision_is_inconclusive_not_pass",
        ],
        "aggregation_rules_prespecified": AGGREGATION_RULES,
        "acceptance_criteria_frozen_before_execution": ACCEPTANCE_CRITERIA,
        "t011_r1_thresholds_preserved": True,
    }
