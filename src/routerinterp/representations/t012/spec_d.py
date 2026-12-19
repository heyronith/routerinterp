"""T012-D exploratory statistical remediation protocol (prep; auth off)."""

from __future__ import annotations

from routerinterp.representations.t012 import spec as _t012b
from routerinterp.representations.t012.spec import (
    COMBINED_MAXIMUM_USD,
    CONTRASTS,
    CONTROL_DIRECTION_SEED,
    EVIDENCE_DIRNAME,
    N_BOOTSTRAP,
    N_EXPERTS_HUGINN,
    N_ROUTING_SITES,
    PRODUCTION_DIRNAME,
    ROUTING_WINDOW_LAYERS,
    SAMPLE_SEED,
    TOP_K,
    VALID_T_RANGE,
)

TASK_ID = "T012-D"
TASK_LABEL = "T012-D — Comprehensive Statistical and Execution Remediation"
PARENT_TASK_ID = "T012-C"
BASELINE = "45455d89bbf69eccc61e949a8c04e3d4fd4645b5"
IER02_REVIEW_COMMIT = "9493d395f81d744ddaf988e6488752e56f125c4c"
PROTOCOL_AUTHORITATIVE_COMMIT = "b9457e3dcf5566f6e6c251ae46800e2f80b991ca"
CORRECTION_DIRNAME = "t012_d"
AMENDMENT_ID = "T012-D-STAT-01"

# Authorization — T012-D-R2 owner-approved Modal CPU cal→analysis (GPU remains off)
CPU_ANALYSIS_AUTHORIZED = True
PAID_EXECUTION_AUTHORIZED = True
GPU_REEXTRACTION_AUTHORIZED = False
CALIBRATION_AUTHORIZED = True
PAID_EXECUTE_ENV = "T012_D_PAID_EXECUTE"
CPU_ANALYSIS_EXECUTE_ENV = "T012_D_CPU_ANALYSIS_EXECUTE"
CALIBRATION_EXECUTE_ENV = "T012_D_CALIBRATION_EXECUTE"
AUTH_PROPAGATION_ENV = "T012_D_AUTH_TOKEN"

ANALYSIS_CPU_APP_NAME = "routerinterp-t012-d-cpu-corrected-analysis"
CALIBRATION_CPU_APP_NAME = "routerinterp-t012-d-cpu-synthetic-calibration"
ROUTING_ANALYSIS_RUN_ID = "T012-D-corrected-exploratory-analysis"
CALIBRATION_RUN_ID = "T012-D-synthetic-calibration"
REUSE_ROUTING_VOLUME_REMOTE = "t012/T012-B-routing-extraction-pilot"

# Sample construction pins
EXPECTED_N_RECORDS = {
    "desperation_versus_other_affect_on_pilot_subset": 120,
    "relaxation_versus_other_affect_on_pilot_subset": 120,
    "relaxation_versus_calmness_on_pilot_subset": 60,
}
N_TOPICS_REQUIRED = 15
N_SOURCE_TRANSITIONS = len(VALID_T_RANGE)  # 7
PILOT_DISCOVERY_N = 120
TFIDF_N_PCS = 8
N_RANDOM_ENSEMBLE = 8
N_SEMANTIC_ENSEMBLE = 8

# Inference pins (method selection frozen before genuine results)
N_NULL_RESAMPLES_MIN = 2000
N_NULL_RESAMPLES_TARGET = 4999
N_DESCRIPTIVE_BOOTSTRAP = 2000
ALPHA = 0.05
PRIMARY_FAMILY = tuple(
    (c, int(layer)) for c in CONTRASTS for layer in ROUTING_WINDOW_LAYERS
)
N_PRIMARY_TESTS = len(PRIMARY_FAMILY)  # 9

# Resource envelope (calibration + genuine analysis on Modal CPU)
PROJECTED_CALIBRATION_CPU_ENVELOPE_USD = 3.0
PROJECTED_ANALYSIS_CPU_ENVELOPE_USD = 4.0
PROJECTED_COMBINED_CPU_ENVELOPE_USD = 7.0
ANALYSIS_CPU_CORES = 8.0
ANALYSIS_CPU_MEMORY_GIB = 32.0
ANALYSIS_CPU_MAX_RUNTIME_SECONDS = 7200.0
ANALYSIS_CPU_WATCHDOG_SECONDS = 8000.0

# Corrected T012-B attributable spend (excludes T011-R2 rows)
T012_B_ATTRIBUTABLE_USD = 0.138474
T012_B_GPU_USD = 0.11627
T012_B_CPU_USD = 0.022204

STATISTICAL_AMENDMENT = {
    "id": AMENDMENT_ID,
    "task": TASK_ID,
    "baseline": BASELINE,
    "ier02_review_commit": IER02_REVIEW_COMMIT,
    "protocol_authoritative_commit": PROTOCOL_AUTHORITATIVE_COMMIT,
    "post_result": True,
    "exploratory": True,
    "attribution": (
        "T012-D consolidated remediation of IER-02 F1–F11. Method selection "
        "frozen before genuine recomputation; not optimized for significance."
    ),
    "preserves_t012_b_artifacts": True,
    "supersedes": (
        "T012-B association claim (withdrawn; not established)",
        "T012-C pseudo-p-corrected association path",
        "T012-C percentile-bootstrap-p Holm decision rule",
    ),
    "sample_construction": {
        "contrast_masks": "contrast_mask_and_labels throughout",
        "expected_n_records": EXPECTED_N_RECORDS,
        "n_topics": N_TOPICS_REQUIRED,
        "n_source_transitions": N_SOURCE_TRANSITIONS,
        "baselines": "discovery_site_mean_mass_on_prescribed_120_pilot",
        "frozen_directions": True,
        "routing_window_layers": list(ROUTING_WINDOW_LAYERS),
    },
    "primary_adjusted_estimand": {
        "name": "rank_regression_projection_t_to_routing_tvd_t_plus_1",
        "response": "tie_aware_ranks_of_next_iteration_routing_tvd_within_source_t",
        "focus": "tie_aware_ranks_of_current_iteration_projection_within_source_t",
        "fixed_effects": "topic_by_iteration",
        "nuisance": (
            "eight_prespecified_lexical_tfidf_pcs",
            "previous_routing_tvd",
        ),
        "texts": "required_from_frozen_pilot_catalog_fail_closed",
        "rank_deficiency": "explicit_fail_or_report_never_silent_omit",
        "report": "adjusted_and_unadjusted_side_by_side",
    },
    "inference": {
        "primary": {
            "method": "null_restricted_wild_cluster_bootstrap_t",
            "clustering": "topic",
            "variance": "small_cluster_CRVE_with_leverage_diagnostics",
            "n_resamples_min": N_NULL_RESAMPLES_MIN,
            "n_resamples_target": N_NULL_RESAMPLES_TARGET,
            "p_value": "monte_carlo_(1+#{|t*|>=|t_obs|})/(B+1)",
        },
        "sensitivity": {
            "method": "freedman_lane_whole_record_trajectory_permutation_within_topic",
            "preserves_iteration_alignment": True,
        },
        "descriptive_intervals": {
            "method": "topic_clustered_percentile_bootstrap",
            "n_bootstrap": N_DESCRIPTIVE_BOOTSTRAP,
            "role": "descriptive_only_not_for_holm",
        },
        "multiplicity": {
            "family_size": N_PRIMARY_TESTS,
            "method": "holm_bonferroni_on_primary_bootstrap_t_p_values",
            "alpha": ALPHA,
        },
        "leave_one_topic_out": True,
        "calibration_failure_policy": "inconclusive_not_significant",
        "assumptions_documented": (
            "exchangeability_of_topic_cluster_wild_weights_under_H0",
            "error_distribution_compatibility_with_wild_bootstrap_t",
            "cluster_independence_across_topics",
        ),
    },
    "controls": {
        "covariance_matched_per_iteration": True,
        "isotropic_per_iteration": True,
        "semantic_discovery_orthogonal_to_affect_subspace": True,
        "identical_masks_covariates_estimands": True,
        "trajectory_permutation_matched_to_primary": True,
    },
    "diagnostics": {
        "preserve_discriminant_pattern_failures": True,
        "exploratory_baseline_centered_routing_profiles": True,
        "same_iteration_and_reverse_lag_not_causal": True,
        "token_policy": "matched_last_token_vs_sequence_aggregate_distinguished",
    },
}

CLAIM_BOUNDARIES = {
    **_t012b.CLAIM_BOUNDARIES,
    "exploratory_only": True,
    "t012_d_scope": (
        "Post-result exploratory remediation and Modal-ready corrected analysis "
        "preparation. Association claims remain unestablished until authorized "
        "reanalysis completes under this locked amendment."
    ),
    "does_not_establish": _t012b.CLAIM_BOUNDARIES["does_not_establish"]
    + (
        "T012-D prep does not recompute genuine associations.",
        "No causal influence of representations on routing.",
        "Calibration success is not implied by suite completion alone.",
    ),
    "withdraws": (
        "T012-B positive scientific association claim "
        "(holm_rejected_any_layer from MULT-01 patch)",
    ),
}

ACCEPTANCE = {
    "require_contrast_masks": True,
    "require_expected_n_records": EXPECTED_N_RECORDS,
    "require_n_topics": N_TOPICS_REQUIRED,
    "require_n_source_transitions": N_SOURCE_TRANSITIONS,
    "require_lexical_texts_fail_closed": True,
    "require_adjusted_and_unadjusted": True,
    "require_wild_cluster_bootstrap_t_primary": True,
    "require_freedman_lane_sensitivity": True,
    "require_holm_family_size": N_PRIMARY_TESTS,
    "calibration_failure_is_inconclusive": True,
    "forbid_gpu_reextraction": True,
    "exploratory_labelling_required": True,
    "null_association_is_valid": True,
}

__all__ = [
    "TASK_ID",
    "TASK_LABEL",
    "BASELINE",
    "AMENDMENT_ID",
    "STATISTICAL_AMENDMENT",
    "CLAIM_BOUNDARIES",
    "ACCEPTANCE",
    "PRIMARY_FAMILY",
    "N_PRIMARY_TESTS",
    "N_NULL_RESAMPLES_MIN",
    "N_NULL_RESAMPLES_TARGET",
    "N_DESCRIPTIVE_BOOTSTRAP",
    "EXPECTED_N_RECORDS",
    "N_TOPICS_REQUIRED",
    "N_SOURCE_TRANSITIONS",
    "TFIDF_N_PCS",
    "CPU_ANALYSIS_AUTHORIZED",
    "PAID_EXECUTION_AUTHORIZED",
    "GPU_REEXTRACTION_AUTHORIZED",
    "CALIBRATION_AUTHORIZED",
    "PROTOCOL_AUTHORITATIVE_COMMIT",
    "T012_B_ATTRIBUTABLE_USD",
    "PROJECTED_COMBINED_CPU_ENVELOPE_USD",
    "ANALYSIS_CPU_APP_NAME",
    "ROUTING_ANALYSIS_RUN_ID",
    "CORRECTION_DIRNAME",
    "CONTRASTS",
    "ROUTING_WINDOW_LAYERS",
    "N_BOOTSTRAP",
    "SAMPLE_SEED",
    "CONTROL_DIRECTION_SEED",
    "N_EXPERTS_HUGINN",
    "TOP_K",
    "N_ROUTING_SITES",
    "EVIDENCE_DIRNAME",
    "PRODUCTION_DIRNAME",
    "COMBINED_MAXIMUM_USD",
    "ALPHA",
    "N_RANDOM_ENSEMBLE",
    "N_SEMANTIC_ENSEMBLE",
    "PILOT_DISCOVERY_N",
    "VALID_T_RANGE",
    "REUSE_ROUTING_VOLUME_REMOTE",
    "PAID_EXECUTE_ENV",
    "CPU_ANALYSIS_EXECUTE_ENV",
    "CALIBRATION_EXECUTE_ENV",
    "AUTH_PROPAGATION_ENV",
    "PROJECTED_ANALYSIS_CPU_ENVELOPE_USD",
    "PROJECTED_CALIBRATION_CPU_ENVELOPE_USD",
    "ANALYSIS_CPU_CORES",
    "ANALYSIS_CPU_MEMORY_GIB",
    "ANALYSIS_CPU_MAX_RUNTIME_SECONDS",
    "ANALYSIS_CPU_WATCHDOG_SECONDS",
    "CALIBRATION_CPU_APP_NAME",
    "CALIBRATION_RUN_ID",
    "T012_B_GPU_USD",
    "T012_B_CPU_USD",
    "IER02_REVIEW_COMMIT",
]
