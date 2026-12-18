"""Frozen T011-R2 planning specification. No thresholds changed from T011-R1."""

from __future__ import annotations

TASK_ID = "T011-R2"
TASK_LABEL = "T011-R2"
BASELINE = "861361f580a73dcd783565791253840c09eb0713"
EVIDENCE_DIRNAME = "t011_r2"
PARENT_EVIDENCE_DIRNAME = "t011_r1"
SAMPLE_SEED = 20261217
TARGET_CATEGORIES = (
    "desperation",
    "relaxation",
    "calmness",
    "frustration",
)
RECORDS_PER_TOPIC_PER_CATEGORY = 2
# Minimal paired design: 15 shared topics × 4 categories × 2 records.
PILOT_N_TOPICS = 15
EXPANDED_N_TOPICS = 30
FULL_N_TOPICS = 60
# Independent re-extraction sessions (proposed; not executed in this $0 task).
PROPOSED_SESSION_A = "t011_r2_session_a_controlled"
PROPOSED_SESSION_B = "t011_r2_session_b_controlled"
# Planning cost anchors from T010-B-R1 measured platform billing.
T010_B_R1_MEASURED_USD = 0.4434424
T010_B_R1_N_NARRATIVES = 370  # 250 primary remaining + 120 denoising
T010_B_R1_WALL_SECONDS = 617.431893029
MEASURED_USD_PER_NARRATIVE = T010_B_R1_MEASURED_USD / T010_B_R1_N_NARRATIVES
WALL_SECONDS_PER_NARRATIVE = T010_B_R1_WALL_SECONDS / T010_B_R1_N_NARRATIVES
# Conservative planning multipliers (platform overhead / queue / retries forbidden
# but startup and monitor overhead still accrue).
PLANNING_COST_MULTIPLIER = 5.0
PLANNING_FIXED_OVERHEAD_USD = 0.25

# Acceptance criteria frozen before any T011-R2 execution.
# These do not modify T011-R1 feasibility thresholds.
ACCEPTANCE_CRITERIA = {
    "preserves_t011_r1_thresholds": True,
    "paired_activation_median_cosine_min": 0.95,
    "paired_activation_cosine_ci95_low_min": 0.90,
    "direction_cosine_between_sessions_min": 0.90,
    "projection_spearman_onto_frozen_t011_r1_eoc_min": 0.90,
    "balanced_session_probe_auroc_ci95_low_max": 0.60,
    "require_identical_record_ids_and_texts": True,
    "require_independent_controlled_sessions": True,
    "forbid_sealed_test_access": True,
    "forbid_automatic_retries": True,
    "forbid_threshold_modification_after_results": True,
}

SPEC_NOTES = {
    "budget_usd": 0.0,
    "planning_only": True,
    "gpu_execution_authorized": False,
    "permutation_rerun": False,
    "sealed_test_access": False,
    "t012": False,
    "preserves_existing_scientific_evidence": True,
    "preserves_t011_r1_thresholds": True,
    "sample_seed": SAMPLE_SEED,
    "pilot_n_topics": PILOT_N_TOPICS,
    "acceptance_criteria_frozen_before_execution": True,
}
