"""Frozen T011-R2 protocol. T011-R1 thresholds unchanged."""

from __future__ import annotations

from routerinterp.representations.t011.spec import N_BOOTSTRAP as FROZEN_N_BOOTSTRAP

TASK_ID = "T011-R2-D-R2"
TASK_LABEL = "T011-R2-D-R2"
PARENT_TASK_ID = "T011-R2-D"
BASELINE = "6c72d9ea917b4e4995aad8611dc853c80eccbd7a"
BASELINE_COMMIT = BASELINE
# Frozen Path-C extraction commit (do not overwrite with analysis implementation SHA).
EXECUTION_SHA_T011_R2_B = "e0dce79d2adc358718cf2c64917d5ea9e448811c"
# Git-committed paired_extraction artifact_hashes.json seal (R2-F2).
PAIRED_EXTRACTION_SEAL_COMMIT = "530dab15fb1d9b00b5a4df00be05b30145855cce"
EVIDENCE_DIRNAME = "t011_r2"
PROTOCOL_DIRNAME = "protocol"
READINESS_DIRNAME = "readiness"
PRODUCTION_DIRNAME = "production_readiness"
EXECUTION_GATE_DIRNAME = "execution_gate"
EXECUTION_INTEGRATION_DIRNAME = "execution_integration"
IER_01_REMEDIATION_DIRNAME = "ier_01_remediation"
PAIRED_EXTRACTION_DIRNAME = "paired_extraction"
CLOSEOUT_CORRECTION_DIRNAME = "closeout_correction"
ANALYSIS_PREPARATION_DIRNAME = "analysis_preparation"
PARENT_EVIDENCE_DIRNAME = "t011_r1"
VOLUME_REMOTE_PREFIX = "t011_r2"
MODELS_VOLUME_NAME = "routerinterp-models"
# Frozen bootstrap count (T011 protocol). Production must use this exactly.
N_BOOTSTRAP = int(FROZEN_N_BOOTSTRAP)
EXTRACTOR_KIND_PATH_C_REMOTE = "path_c_remote"
EXTRACTOR_KIND_MOCK = "mock"
PRODUCTION_EXTRACTOR_KIND = EXTRACTOR_KIND_PATH_C_REMOTE
SAMPLE_SEED = 20261217
TARGET_CATEGORIES = (
    "desperation",
    "relaxation",
    "calmness",
    "frustration",
)
RECORDS_PER_TOPIC_PER_CATEGORY = 2
PILOT_N_TOPICS = 15
EXPANDED_N_TOPICS = 30
FULL_N_TOPICS = 60
PILOT_N_RECORDS = (
    PILOT_N_TOPICS * len(TARGET_CATEGORIES) * RECORDS_PER_TOPIC_PER_CATEGORY
)
N_ITERATIONS = 8  # all recurrence iterations; end-of-core is index 7
REQUIRED_MODEL_DIM = 1536
PROPOSED_SESSION_A = "t011_r2_session_a_controlled"
PROPOSED_SESSION_B = "t011_r2_session_b_controlled"
RUN_ID_SESSION_A = "T011-R2-session-a-pilot-extraction"
RUN_ID_SESSION_B = "T011-R2-session-b-pilot-extraction"
HISTORICAL_SESSION_RECOVERED = "t010_b_recovered_primary"
HISTORICAL_SESSION_RESUME = "t010_b_r1_new_extraction"

PRESCRIBED_CONTRASTS = (
    "desperation_versus_other_affect_on_pilot_subset",
    "relaxation_versus_other_affect_on_pilot_subset",
    "relaxation_versus_calmness_on_pilot_subset",
)

# Planning cost anchors (unchanged). Ceiling amended by research owner for
# T011-R2 session reproducibility ($15 cumulative); this gate remains $0 and
# does not launch GPU until post-audit authorization.
T010_B_R1_MEASURED_USD = 0.4434424
T010_B_R1_N_NARRATIVES = 370
T010_B_R1_WALL_SECONDS = 617.431893029
MEASURED_USD_PER_NARRATIVE = T010_B_R1_MEASURED_USD / T010_B_R1_N_NARRATIVES
WALL_SECONDS_PER_NARRATIVE = T010_B_R1_WALL_SECONDS / T010_B_R1_N_NARRATIVES
PLANNING_COST_MULTIPLIER = 5.0
PLANNING_FIXED_OVERHEAD_USD = 0.25
HISTORICAL_PLANNING_CEILING_USD = 1.69  # superseded; preserved for evidence
PILOT_PLANNING_CEILING_USD = 15.0  # cumulative T011-R2 expenditure ceiling
# Current cumulative execution ceiling (T011 phase; not lifetime project budget).
PROJECT_CUMULATIVE_CEILING_USD = 30.0
# Disabled after T011-R2-B extraction; historical provenance retained.
GPU_EXECUTION_AUTHORIZED = False
# Modal CPU analysis: $2.50 envelope owner-approved; disabled until CI verifies
# the torch-image correction, then re-enabled for one detached run.
CPU_ANALYSIS_AUTHORIZED = False
PAID_EXECUTE_ENV = "T011_R2_PAID_EXECUTE"
CPU_ANALYSIS_EXECUTE_ENV = "T011_R2_CPU_ANALYSIS_EXECUTE"
AUTH_PROPAGATION_ENV = "T011_R2_AUTH_TOKEN"
PAIRED_EXTRACTION_RUN_ID = "T011-R2-B-paired-path-c-extraction"

# T010-aligned L40S envelope for one session container (paired = ×2).
# single_use_containers=True guarantees a fresh OS process / CUDA context per
# session input (IER-01-F1). Sequential cold starts with max_containers=1.
PRODUCTION_RESOURCE_SPEC = {
    "cpu_cores": 8.0,
    "memory_gib": 48.0,
    "gpu": "L40S",
    "max_runtime_seconds": 1800.0,
    "startup_overhead_seconds": 300.0,
    "startup_timeout_seconds": 300.0,
    "scaledown_window_seconds": 10.0,
    "storage_gib_months": 1.0,
    "network_egress_gib": 0.5,
    "max_containers": 1,
    "min_containers": 0,
    "retries": 0,
    "single_use_containers": True,
}
AGGREGATE_WATCHDOG_SECONDS = 2110.0  # 1800 + 300 + 10 buffer

# Modal CPU analysis preparation (T011-R2-D; paid launch not authorized here).
ANALYSIS_CPU_APP_NAME = "routerinterp-t011-r2-cpu-analysis"
ANALYSIS_CPU_CORES = 8.0
ANALYSIS_CPU_MEMORY_GIB = 32.0
ANALYSIS_CPU_MAX_RUNTIME_SECONDS = 3600.0
ANALYSIS_CPU_STARTUP_TIMEOUT_SECONDS = 300.0
ANALYSIS_CPU_WATCHDOG_SECONDS = 4000.0  # runtime + startup + buffer
ANALYSIS_CPU_RUN_ID = "T011-R2-D-R2-cpu-analysis"
# Owner-approved single-container envelope for genuine analyze on preserved activations.
ANALYSIS_CPU_PROJECTED_ENVELOPE_USD = 2.50
ANALYSIS_CPU_VOLUME_REMOTE = f"{VOLUME_REMOTE_PREFIX}/cpu_analysis"
# Frozen Path-C extraction app_id (530dab1); launch-scoped remote volume trees.
PATH_C_EXTRACTION_APP_ID = "ap-LsK2EjM5lqXNLPb3Jz3zK1"
PATH_C_ACTIVATIONS_VOLUME_REMOTE = (
    f"{VOLUME_REMOTE_PREFIX}/{PATH_C_EXTRACTION_APP_ID}"
)
PATH_C_ACTIVATIONS_MOUNT_ROOT = f"/models/{PATH_C_ACTIVATIONS_VOLUME_REMOTE}"
ANALYSIS_CPU_OUTPUT_VOLUME_REMOTE = f"{ANALYSIS_CPU_VOLUME_REMOTE}/outputs"
ANALYSIS_CPU_OUTPUT_MOUNT = f"/models/{ANALYSIS_CPU_OUTPUT_VOLUME_REMOTE}"
HISTORICAL_ACTIVATIONS_IMAGE_RELPATH = "execution_records/t010_b_r1/artifacts"
# Lifetime project Modal budget is a planning target, not an auto-stop threshold.
LIFETIME_PROJECT_PLANNING_TARGET_USD = 100.0

# Extraction pins (Path-C; match T010-B-R1 identity).
EXTRACTION_PINS = {
    "policy_id": "ITR-01-R3-path-C-locked",
    "path_id": "C",
    "hub_id": "IFM/LoopedLM-P1-moe-huginn-500b",
    "hub_revision": "f1321d5272a11348d5093ad7ab1d310eb9de2e11",
    "checkpoint_id": "checkpoint_0119210",
    "checkpoint_hash": (
        "9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421"
    ),
    "tokenizer_revision": "f1321d5272a11348d5093ad7ab1d310eb9de2e11",
    "tokenizer_json_sha256": (
        "e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944"
    ),
    "dtype": "bfloat16",
    "gpu": "L40S",
    "pinned_image_id": "im-9L567yuhHDNcr53kiOtBEC",
    "torch_cuda_pin": "2.6.0+cu124",
    "capture_site": "end_of_core_carried_state_before_input_reinjection",
    "n_recurrences": N_ITERATIONS,
    "physical_layer": 19,
    "batch_size": 1,
    "add_bos": True,
    "add_eos": False,
    "special_token_policy": "bos_no_eos",
    "inference_mode_required": True,
    "independent_process_per_session": True,
    "independent_model_initialization_per_session": True,
}

HARDWARE_PINS = {
    "gpu": EXTRACTION_PINS["gpu"],
    "pinned_image_id": EXTRACTION_PINS["pinned_image_id"],
    "torch_cuda_pin": EXTRACTION_PINS["torch_cuda_pin"],
    "dtype": EXTRACTION_PINS["dtype"],
    "batch_size": EXTRACTION_PINS["batch_size"],
}

DIRECTION_MODES = {
    "identical_sample": (
        "directions estimated on the identical pilot records and contrast "
        "definitions; primary acceptance target for direction cosine"
    ),
    "full_discovery_frozen": (
        "frozen T011-R1 end-of-core / per-iteration full_discovery directions; "
        "reporting-only comparison and projection diagnostics, not the "
        "primary gate"
    ),
}

# Pairwise activation/projection comparisons required.
PAIRWISE_COMPARES = (
    "historical_versus_session_a",
    "historical_versus_session_b",
    "session_a_versus_session_b",
)

# Acceptance criteria (protocol finalization). Do not modify T011-R1 thresholds.
ACCEPTANCE_CRITERIA = {
    "preserves_t011_r1_thresholds": True,
    "paired_activation_median_cosine_min": 0.95,
    "paired_activation_cosine_ci95_low_min": 0.90,
    "direction_cosine_identical_sample_min": 0.90,
    "projection_spearman_identical_sample_min": 0.90,
    # Session confound: upper 95% CI must be ≤ 0.60 (not lower bound).
    "balanced_session_probe_auroc_ci95_high_max": 0.60,
    # Precision gate: CI width above this → inconclusive (not pass).
    "max_ci_width_for_decisive_call": 0.20,
    "min_topic_clusters_for_session_probe": 10,
    "require_identical_record_ids_and_texts": True,
    "require_independent_controlled_sessions": True,
    "forbid_sealed_test_access": True,
    "forbid_automatic_retries": True,
    "forbid_threshold_modification_after_results": True,
    "require_clean_committed_execution_sha": True,
    # Historical reproducibility may not hide construct-specific failures.
    "require_historical_primary_constructs_individually": True,
    "historical_primary_constructs": ("desperation", "relaxation"),
}

# Prespecified aggregation across categories and iterations.
AGGREGATION_RULES = {
    "activation_and_projection": {
        "unit": "record_pair_by_iteration",
        "within_category_summary": "median_across_iterations",
        "across_category_summary": "median_across_categories",
        "bootstrap": "topic_clustered_resampling_keeping_paired_records_together",
        "pass_requires": [
            "overall_median_meets_threshold",
            "at_least_three_of_four_categories_meet_within_category_median",
        ],
        "historical_pass_requires": [
            "overall_median_meets_threshold",
            "desperation_category_median_meets_threshold",
            "relaxation_category_median_meets_threshold",
        ],
        "insufficient_precision": (
            "ci95_width > max_ci_width_for_decisive_call → inconclusive"
        ),
    },
    "direction_identical_sample": {
        "contrasts": list(PRESCRIBED_CONTRASTS),
        "n_iterations": N_ITERATIONS,
        "estimate_on": "identical_pilot_records_and_contrast_definitions",
        "sample_masks": "contrast_specific",
        "compare": [
            "session_a_versus_session_b",
            "historical_versus_session_a",
            "historical_versus_session_b",
        ],
        "distinguish_from": "full_discovery_frozen_t011_r1_eoc_directions",
        "within_contrast_summary": "median_across_iterations",
        "across_contrast_summary": "median_across_contrasts",
        "pass_requires": [
            "overall_median_meets_threshold",
            "every_contrast_median_meets_threshold",
        ],
    },
    "projection_identical_sample": {
        "contrasts": list(PRESCRIBED_CONTRASTS),
        "n_iterations": N_ITERATIONS,
        "sample_masks": "contrast_specific",
        "spearman": "tie_aware_average_ranks",
        # IER-01-R1-N1 attributed clarification (research-lead task T011-R2-C):
        # gate the global paired-projection Spearman per iteration, summarise by
        # median across iterations, and form CIs by topic-clustered resampling
        # that recomputes that statistic (no within-topic Spearman pooling;
        # no fabricated fallback replicates). Threshold unchanged at 0.90.
        "observed_statistic": (
            "median_across_iterations_of_global_tie_aware_spearman_on_masked_records"
        ),
        "bootstrap": (
            "topic_clustered_resampling_recomputing_observed_statistic;"
            "paired_records_stay_together"
        ),
        "pass_requires": [
            "overall_median_meets_threshold",
            "every_contrast_median_meets_threshold",
        ],
    },
    "session_probe": {
        "cv_grouping": "topic",
        "bootstrap_grouping": "topic",
        "paired_records_stay_together": True,
        "pass": "ci95_high <= balanced_session_probe_auroc_ci95_high_max",
        "fail": "ci95_low > balanced_session_probe_auroc_ci95_high_max",
        "inconclusive": (
            "neither pass nor fail, including insufficient precision "
            "(ci width too large or topic-cluster count below minimum)"
        ),
    },
    "historical_discrepancy_reporting": {
        "stratify_by": ["original_extraction_session", "research_category"],
        "metrics": [
            "activation_cosine_historical_versus_a",
            "activation_cosine_historical_versus_b",
            "projection_spearman_historical_versus_a",
            "projection_spearman_historical_versus_b",
        ],
        "decision_role": "reporting_only_not_primary_gate",
    },
    "unified_decision": {
        "components": [
            "activation",
            "direction_identical_sample",
            "projection_identical_sample",
            "session_probe",
        ],
        "pass": "every_component_pass",
        "fail": "any_component_fail",
        "inconclusive": "otherwise_including_any_inconclusive",
    },
}

SPEC_NOTES = {
    "budget_usd": 0.0,
    "production_readiness": True,
    "execution_gate": True,
    "execution_integration": False,  # withdrawn pending IER-01 re-review
    "ier_01_remediation": True,
    "gpu_execution_authorized": False,
    "reuses_t010_modal_infrastructure": True,
    "analysis_never_defaults_to_synthetic": True,
    "n_bootstrap": N_BOOTSTRAP,
    "single_use_containers": True,
    "pilot_planning_ceiling_usd": PILOT_PLANNING_CEILING_USD,
    "historical_planning_ceiling_usd": HISTORICAL_PLANNING_CEILING_USD,
    "pilot_planning_ceiling_usd_retained": PILOT_PLANNING_CEILING_USD,
    "permutation_rerun": False,
    "sealed_test_access": False,
    "t012": False,
    "preserves_existing_scientific_evidence": True,
    "preserves_t011_r1_thresholds": True,
    "retains_120_record_pilot": True,
    "sample_seed": SAMPLE_SEED,
    "acceptance_criteria_frozen_before_execution": True,
    "n_iterations": N_ITERATIONS,
    "required_model_dim": REQUIRED_MODEL_DIM,
    "prescribed_contrasts": list(PRESCRIBED_CONTRASTS),
    "never_fabricate_activations": True,
    "independent_process_per_session": True,
    "unresolved_limitations": [
        "t011_r1_addendum_lexical_residualization_indirect_cross_fold_dependency",
        "permutation_convergence_diagnostics_not_rerun_under_t011_r2",
    ],
}
