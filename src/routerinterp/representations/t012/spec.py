"""Frozen T012-A router-visibility validation and execution preparation."""

from __future__ import annotations

from routerinterp.architecture.mapping import (
    END_OF_CORE_PHYSICAL_LAYER,
    PRIMARY_ROUTING_MEASUREMENT_LAYERS,
)
from routerinterp.representations.t011_r2.spec import (
    N_BOOTSTRAP as T011_N_BOOTSTRAP,
)
from routerinterp.representations.t011_r2.spec import (
    N_ITERATIONS,
    PILOT_N_RECORDS,
    PILOT_N_TOPICS,
    PRESCRIBED_CONTRASTS,
    REQUIRED_MODEL_DIM,
    TARGET_CATEGORIES,
)

TASK_ID = "T012-A"
TASK_LABEL = "T012-A — Router Visibility Validation and Execution Preparation"
BASELINE = "a5adad194b7df7dc74c95d8680955edc88aaf895"
EVIDENCE_DIRNAME = "t012"
PARENT_T011_R1 = "t011_r1"
PARENT_T011_R2 = "t011_r2"
PILOT_SAMPLE_RELPATH = f"execution_records/{PARENT_T011_R2}/sample_pilot.json"
FROZEN_DIRECTIONS_RELPATH = f"execution_records/{PARENT_T011_R1}/directions.json"
PAIRED_ACTIVATIONS_RELPATH = (
    f"execution_records/{PARENT_T011_R2}/paired_extraction/activations"
)

# Partition / claim locks
DISCOVERY_PARTITION_ONLY = True
CAUSAL_INTERVENTIONS_AUTHORIZED = False
PAID_EXECUTION_AUTHORIZED = False
T013_STARTED = False
IPR03_STARTED = False

# Architecture pins (T006-verified)
END_OF_CORE_LAYER = END_OF_CORE_PHYSICAL_LAYER  # 19
ROUTING_WINDOW_LAYERS = PRIMARY_ROUTING_MEASUREMENT_LAYERS  # (8, 9, 10)
N_EXPERTS_HUGINN = 128  # Huginn-500B MoE expert count (runtime cfg)
TOP_K = 2
LOOP_TIMES = N_ITERATIONS  # 8
MODEL_DIM = REQUIRED_MODEL_DIM  # 1536

# Observational pairing: projection at end-of-core iteration t → routing at t+1
PROJECTION_ITERATION_OFFSET = 0  # end-of-core of iteration t
ROUTING_ITERATION_OFFSET = 1  # early recurrent layers of iteration t+1
VALID_T_RANGE = tuple(range(0, LOOP_TIMES - 1))  # t in 0..6 ⇒ t+1 in 1..7

# Reuse T011 pilot / contrasts / bootstrap
N_BOOTSTRAP = int(T011_N_BOOTSTRAP)
PILOT_RECORDS = PILOT_N_RECORDS
PILOT_TOPICS = PILOT_N_TOPICS
CATEGORIES = TARGET_CATEGORIES
CONTRASTS = PRESCRIBED_CONTRASTS
SAMPLE_SEED = 20261219

# Auth / Modal (fail-closed until research-lead authorization)
GPU_ROUTING_EXTRACTION_AUTHORIZED = False
CPU_ROUTING_ANALYSIS_AUTHORIZED = False
PAID_EXECUTE_ENV = "T012_PAID_EXECUTE"
AUTH_PROPAGATION_ENV = "T012_AUTH_TOKEN"
ROUTING_EXTRACTION_RUN_ID = "T012-A-routing-extraction-pilot"
ROUTING_ANALYSIS_RUN_ID = "T012-A-routing-observational-analysis"
ROUTING_APP_NAME = "routerinterp-t012-a-routing-visibility"
VOLUME_REMOTE_PREFIX = "t012"
MODELS_VOLUME_NAME = "routerinterp-models"

# Resource envelope planning (not authorized to spend)
EXTRACTION_GPU = "L40S"
EXTRACTION_CPU_CORES = 8.0
EXTRACTION_MEMORY_GIB = 48.0
EXTRACTION_MAX_RUNTIME_SECONDS = 2400.0
EXTRACTION_STARTUP_TIMEOUT_SECONDS = 300.0
EXTRACTION_WATCHDOG_SECONDS = 2800.0
# Conservative planning envelope for one discovery-pilot routing co-extraction.
# Anchored to T011-R2-B measured paired extraction ($0.238578 / 240 narrative-forwards)
# with routing-trace overhead factor; owner must approve before paid launch.
PROJECTED_EXTRACTION_ENVELOPE_USD = 4.0
PROJECTED_ANALYSIS_CPU_ENVELOPE_USD = 2.5
PREPARATION_BUDGET_USD = 0.0

# Acceptance criteria (frozen before examining new associations)
ACCEPTANCE = {
    "alignment_required": True,
    "require_discovery_partition": True,
    "forbid_causal_interventions": True,
    "forbid_sealed_test_access": True,
    "preserve_frozen_t011_r1_directions": True,
    "require_identical_record_ids_and_texts": True,
    "routing_fields_required": (
        "router_logits",
        "expert_indices",
        "routing_weights",
        "tokens_per_expert",
    ),
    "alignment_axes": (
        "token",
        "layer",
        "recurrent_iteration",
        "expert",
        "top_k_slot",
    ),
    # Observational association gates are *prespecified*; thresholds are
    # locked for the future paid analysis and must not be tuned post-hoc.
    "observational_association": {
        "primary_estimand": (
            "topic_clustered_spearman_of_projection_at_t_vs_routing_magnitude_at_t_plus_1"
        ),
        "magnitude_metric": "total_variation_distance_of_mean_expert_mass",
        "discriminant_pattern_metric": (
            "cosine_of_expert_mass_profiles_across_contrasts"
        ),
        "n_bootstrap": N_BOOTSTRAP,
        "min_valid_bootstrap_replicates": N_BOOTSTRAP,
        "grouping": "topic",
        "paired_records_stay_together": True,
        # Directional association: |Spearman| CI must exclude 0 for pass on
        # primary affect contrasts under magnitude channel; discriminant-pattern
        # channel judged separately (F-N2).
        "magnitude_spearman_abs_ci95_low_min": 0.0,  # exclude 0 ⇒ low > 0 after abs
        "require_ci_excludes_zero_for_magnitude_pass": True,
        "discriminant_pattern_distinctness_cosine_max": 0.95,
        "negative_control_spearman_abs_ci95_high_max": 0.25,
    },
    "controls_prespecified": (
        "topic",
        "lexical_tfidf",
        "semantic_non_affect",
        "recurrence_depth",
        "previous_routing",
    ),
    "negative_controls_prespecified": (
        "shuffle_projection_within_topic",
        "same_iteration_t_to_t",
        "random_direction_projection",
        "future_to_past_t_plus_1_to_t",
    ),
}

CLAIM_BOUNDARIES = {
    "observational_only": True,
    "establishes": (
        "Whether frozen affect projections at iteration t are observationally "
        "associated with expert routing at early recurrent layers of iteration "
        "t+1 on the discovery pilot, under prespecified magnitude vs "
        "discriminant-pattern criteria (IPR-01-F-N2)."
    ),
    "does_not_establish": (
        "Causal influence of representations on routing (requires T013+ "
        "interventions).",
        "Affect specificity beyond the locked T011/T011-R1 discovery claims.",
        "IPR-03 clearance.",
    ),
}

INFRASTRUCTURE_REUSE = {
    "instrumentation": (
        "routerinterp.instrumentation.hooks.InstrumentationRecord.routing",
        "routerinterp.runtime.moe.RoutingTrace",
        "routerinterp.architecture.mapping.PRIMARY_ROUTING_MEASUREMENT_LAYERS",
    ),
    "execution": (
        "T010/T011-R2 Path-C Modal L40S patterns",
        "detached launch + launch_state persistence",
        "AggregateWatchdog + ExpenditureWatchdog",
        "verified termination + stage-hash sealing + measured billing",
    ),
    "representations": (
        "frozen T011-R1 directions.json",
        "T011-R2 discovery pilot sample_pilot.json (120 records)",
        "T011-R2 prescribed contrasts",
    ),
}
