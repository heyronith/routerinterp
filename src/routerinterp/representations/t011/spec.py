"""Frozen T011 analysis specification. Do not change after inspecting results."""

from __future__ import annotations

TASK_ID = "T011"
TASK_LABEL = "T011"
BASELINE = "4772a5616fb36b0d32ea9e126d015a707b26e705"
EVIDENCE_DIRNAME = "t011"
ANALYSIS_SEED = 20261216
BOOTSTRAP_SEED = 20261217
PERMUTATION_SEED = 20261218
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 4
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 200
LOGISTIC_C_GRID = (0.01, 0.1, 1.0, 10.0)
LOGISTIC_MAX_ITER = 40
LOGISTIC_TOL = 1e-6
RIDGE_LEXICAL_LAMBDA = 1.0
TFIDF_MIN_DF = 2
STANDARDIZE_EPS = 1e-8
END_OF_CORE_ITERATION = 7
REPORTING_ALPHA = 0.05
CHANCE_AUROC = 0.5
PRIMARY_CONSTRUCTS = ("desperation", "relaxation")
EXPLORATORY_CONSTRUCTS = ("fear",)
SAME_QUADRANT_DISCRIMINANT = "calmness"
AFFECTIVE_CATEGORIES = (
    "desperation",
    "relaxation",
    "fear",
    "calmness",
    "anxiety",
    "frustration",
)
PRIMARY_NEUTRAL_CATEGORY = "neutral"
RELATED_DISCRIMINANT_PAIRS = (
    ("relaxation", "calmness"),
    ("desperation", "anxiety"),
    ("desperation", "fear"),
    ("desperation", "frustration"),
    ("relaxation", "anxiety"),
    ("relaxation", "frustration"),
    ("relaxation", "fear"),
)
DIRECTION_METHOD = "unit_difference_of_means"
PROBE_METHOD = "l2_logistic_regression"
LEXICAL_BASELINES = ("bag_of_words", "tfidf")
BOW_ENCODING = "binary_presence"
NATURAL_RANGE_PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
RECOVERED_PRIMARY_COUNT = 590
ARTIFACT_ROOT = "execution_records/t010_b_r1/artifacts/extraction"
PRIMARY_POOL = "primary"
DENOISING_POOL = "denoising_neutral"
FORBIDDEN_PARTITIONS = frozenset({"validation", "test"})
SESSION_RECOVERED = "t010_b_recovered_primary"
SESSION_RESUME = "t010_b_r1_new_extraction"
SESSION_BOTH_CATEGORIES = ("frustration",)
LEXICAL_FIT_SCOPE = "once_per_contrast_iteration_invariant"
PERMUTATION_C_RULE = "modal_inner_selected_c_from_unpermuted_probe"
RESIDUALIZE_TARGETS = ("direction_oof_projections", "probe_oof_scores")

SPEC_NOTES = {
    "partition": "discovery_only",
    "validation_activations_exist": False,
    "test_access": False,
    "nested_cv": "topic_grouped",
    "preprocessing_scope": "training_folds_only",
    "direction_contrast": "target_versus_other_affective_primary_categories",
    "primary_neutral_role": "separate_control_contrast",
    "denoising_role": "separate_projection_diagnostics_not_primary_auroc",
    "iteration_selection": "report_all_eight_do_not_select_retrospectively",
    "end_of_core_gate_iteration": END_OF_CORE_ITERATION,
    "lexical_fit_scope": LEXICAL_FIT_SCOPE,
    "bow_encoding": BOW_ENCODING,
    "permutation_c_rule": PERMUTATION_C_RULE,
    "residualize_targets": list(RESIDUALIZE_TARGETS),
    "session_category_collinearity": (
        "Recovered T010-B primary records are the first 590 sorted catalog IDs. "
        "Desperation is entirely recovered; relaxation and primary-neutral are "
        "entirely resume-extracted. Frustration is the only category present in "
        "both sessions. Session confounding for the primary constructs cannot be "
        "identified separately from category."
    ),
    "feasibility_reporting": (
        "end_of_core independent-probe AUROC permutation p <= 0.05 "
        "and topic-clustered 95% CI lower bound > 0.5; "
        "lexical comparison reported without treating probe superiority "
        "as proof of a functional state"
    ),
    "negative_findings": "report_without_threshold_changes",
    "human_validation": "deferred_not_claimed",
    "auxiliary_vad_sample_expansion": False,
}
