"""Frozen T012-B production router-visibility protocol.

Extends T012-A preparation. Expert count pinned to HuginnRuntimeConfig
(``num_experts=25``, ``num_activated_experts=2``), not an incorrect 128.
"""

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
from routerinterp.runtime.config import HuginnRuntimeConfig

_CFG = HuginnRuntimeConfig()

TASK_ID = "T012-B"
TASK_LABEL = "T012-B — Production Router Visibility Experiment"
PARENT_TASK_ID = "T012-A"
BASELINE = "cc32e203d11785314301a6181da584d70c073812"
EVIDENCE_DIRNAME = "t012"
PRODUCTION_DIRNAME = "production"
PARENT_T011_R1 = "t011_r1"
PARENT_T011_R2 = "t011_r2"
PILOT_SAMPLE_RELPATH = f"execution_records/{PARENT_T011_R2}/sample_pilot.json"
FROZEN_DIRECTIONS_RELPATH = f"execution_records/{PARENT_T011_R1}/directions.json"
PAIRED_ACTIVATIONS_RELPATH = (
    f"execution_records/{PARENT_T011_R2}/paired_extraction/activations"
)
# Prefer session A seals for co-extraction hash checks (single-session design).
REFERENCE_SESSION_ID = "t011_r2_session_a_controlled"
REFERENCE_ACTIVATIONS_RELPATH = (
    f"{PAIRED_ACTIVATIONS_RELPATH}/{REFERENCE_SESSION_ID}"
)

DISCOVERY_PARTITION_ONLY = True
CAUSAL_INTERVENTIONS_AUTHORIZED = False
T013_STARTED = False
IPR03_STARTED = False

END_OF_CORE_LAYER = END_OF_CORE_PHYSICAL_LAYER  # 19
ROUTING_WINDOW_LAYERS = PRIMARY_ROUTING_MEASUREMENT_LAYERS  # (8, 9, 10)
N_EXPERTS_HUGINN = int(_CFG.num_experts)  # 25
TOP_K = int(_CFG.num_activated_experts)  # 2
LOOP_TIMES = N_ITERATIONS  # 8
N_ROUTING_SITES = LOOP_TIMES * len(ROUTING_WINDOW_LAYERS)  # 24
MODEL_DIM = REQUIRED_MODEL_DIM  # 1536

VALID_T_RANGE = tuple(range(0, LOOP_TIMES - 1))  # t in 0..6 ⇒ t+1 in 1..7

N_BOOTSTRAP = int(T011_N_BOOTSTRAP)  # 2000
PILOT_RECORDS = PILOT_N_RECORDS  # 120
PILOT_TOPICS = PILOT_N_TOPICS
CATEGORIES = TARGET_CATEGORIES
CONTRASTS = PRESCRIBED_CONTRASTS
SAMPLE_SEED = 20261219
CONTROL_DIRECTION_SEED = 20261220

# Auth — flipped only under owner-authorized paid execution
GPU_ROUTING_EXTRACTION_AUTHORIZED = False
CPU_ROUTING_ANALYSIS_AUTHORIZED = False
PAID_EXECUTION_AUTHORIZED = False
PAID_EXECUTE_ENV = "T012_PAID_EXECUTE"
CPU_ANALYSIS_EXECUTE_ENV = "T012_CPU_ANALYSIS_EXECUTE"
AUTH_PROPAGATION_ENV = "T012_AUTH_TOKEN"

ROUTING_EXTRACTION_RUN_ID = "T012-B-routing-extraction-pilot"
ROUTING_ANALYSIS_RUN_ID = "T012-B-routing-observational-analysis"
ROUTING_APP_NAME = "routerinterp-pytorch-l40s-t012-b-routing"
ANALYSIS_CPU_APP_NAME = "routerinterp-t012-b-cpu-analysis"
VOLUME_REMOTE_PREFIX = "t012"
MODELS_VOLUME_NAME = "routerinterp-models"

EXTRACTION_GPU = "L40S"
EXTRACTION_CPU_CORES = 8.0
EXTRACTION_MEMORY_GIB = 48.0
EXTRACTION_MAX_RUNTIME_SECONDS = 2400.0
EXTRACTION_STARTUP_TIMEOUT_SECONDS = 300.0
EXTRACTION_WATCHDOG_SECONDS = 2800.0
PROJECTED_EXTRACTION_ENVELOPE_USD = 4.0
PROJECTED_ANALYSIS_CPU_ENVELOPE_USD = 2.5
COMBINED_MAXIMUM_USD = 6.5
PREPARATION_BUDGET_USD = 0.0

ANALYSIS_CPU_CORES = 8.0
ANALYSIS_CPU_MEMORY_GIB = 32.0
ANALYSIS_CPU_MAX_RUNTIME_SECONDS = 3600.0
ANALYSIS_CPU_STARTUP_TIMEOUT_SECONDS = 300.0
ANALYSIS_CPU_WATCHDOG_SECONDS = 4000.0

# --- Estimand resolution (T012-B): replace entropy scalar with TVD ---
# Primary per-record magnitude scalar Y at (t+1, layer):
#   TVD( record_expert_mass, discovery_mean_expert_mass_at_same_site )
# Contrast-level magnitude remains TVD between arm mean masses.
# Discriminant-pattern remains cosine of arm mean masses.
# Entropy is retired as an association scalar (documented inconsistency fix).
ESTIMAND_RESOLUTION = {
    "id": "T012-B-ESTIMAND-01",
    "retired": "entropy_of_mean_expert_mass_as_association_scalar",
    "primary_per_record_magnitude_scalar": (
        "tvd_of_record_expert_mass_vs_discovery_site_mean_mass"
    ),
    "contrast_magnitude_metric": "total_variation_distance_of_mean_expert_mass",
    "discriminant_pattern_metric": "cosine_of_expert_mass_profiles_across_contrasts",
    "association": (
        "topic_clustered_tie_aware_spearman_of_projection_at_t_vs_"
        "per_record_tvd_magnitude_at_t_plus_1_layer_specific"
    ),
    "layer_policy": (
        "Compute expert-mass and associations per layer in {8,9,10} first; "
        "aggregate across layers only after per-layer statistics exist "
        "(median across layers)."
    ),
    "rationale": (
        "T012-A mixed TVD (contrast magnitude) with entropy (association "
        "scalar). T012-B unifies on TVD so magnitude channels are comparable."
    ),
}

ACCEPTANCE = {
    "alignment_required": True,
    "require_discovery_partition": True,
    "forbid_causal_interventions": True,
    "forbid_sealed_test_access": True,
    "preserve_frozen_t011_r1_directions": True,
    "require_identical_record_ids_and_texts": True,
    "require_n_routing_sites": N_ROUTING_SITES,
    "require_n_experts": N_EXPERTS_HUGINN,
    "require_top_k": TOP_K,
    "require_activation_hash_match_t011_r2": True,
    "routing_fields_required": (
        "router_logits",
        "expert_indices",
        "routing_weights",
        "tokens_per_expert",
    ),
    "observational_association": {
        "primary_estimand": ESTIMAND_RESOLUTION["association"],
        "magnitude_metric": ESTIMAND_RESOLUTION["contrast_magnitude_metric"],
        "per_record_magnitude_scalar": ESTIMAND_RESOLUTION[
            "primary_per_record_magnitude_scalar"
        ],
        "discriminant_pattern_metric": ESTIMAND_RESOLUTION[
            "discriminant_pattern_metric"
        ],
        "n_bootstrap": N_BOOTSTRAP,
        "min_valid_bootstrap_replicates": N_BOOTSTRAP,
        "grouping": "topic",
        "paired_records_stay_together": True,
        "spearman": "tie_aware_average_ranks",
        "require_ci_excludes_zero_for_positive_association": True,
        "discriminant_pattern_distinctness_cosine_max": 0.95,
        "null_association_is_valid_scientific_result": True,
        "technical_visibility_distinct_from_positive_association": True,
    },
    "controls_prespecified": (
        "topic",
        "lexical_tfidf",
        "semantic_non_affect",
        "recurrence_depth",
        "previous_routing",
    ),
    # Proper negative controls (expected near-null under well-specified noise)
    "negative_controls_prespecified": (
        "shuffle_projection_within_topic",
        "random_direction_projection",
        "covariance_matched_random_direction",
    ),
    # Temporal diagnostics — NOT required to be null
    "temporal_diagnostics_prespecified": (
        "same_iteration_t_to_t",
        "future_to_past_t_plus_1_to_t",
    ),
    "multiplicity": {
        "family": "primary_contrasts_x_layers",
        "method": "holm_bonferroni_on_two_sided_ci_exclude_zero_tests",
        "reporting": "also_report_unadjusted_per_layer_and_median_across_layers",
    },
}

CLAIM_BOUNDARIES = {
    "observational_only": True,
    "technical_router_visibility": (
        "Successful capture of aligned routing sites with checkpoint-verified "
        "expert count/top-k and activation hash co-verification."
    ),
    "positive_scientific_association": (
        "Prespecified observational association gates; a null result "
        "(CI includes 0 after multiplicity) is a valid scientific outcome."
    ),
    "does_not_establish": (
        "Causal influence of representations on routing.",
        "Affect specificity beyond locked T011/T011-R1 claims.",
        "IPR-03 clearance.",
    ),
}

INFRASTRUCTURE_REUSE = {
    "execution": [
        "T010/T011-R2 Path-C Modal L40S patterns",
        "detached launch + launch_state persistence",
        "AggregateWatchdog + ExpenditureWatchdog",
        "verified termination + stage-hash sealing + measured billing",
    ],
    "instrumentation": [
        "routerinterp.instrumentation.hooks.InstrumentationRecord.routing",
        "routerinterp.runtime.moe.RoutingTrace",
        "routerinterp.architecture.mapping.PRIMARY_ROUTING_MEASUREMENT_LAYERS",
    ],
    "representations": [
        "frozen T011-R1 directions.json",
        "T011-R2 discovery pilot sample_pilot.json (120 records)",
        "T011-R2 prescribed contrasts",
        "T011-R2 session-A activation_sha256 co-verification",
    ],
    "pins_source": "routerinterp.representations.t011_r2.spec.EXTRACTION_PINS",
}

# Soft reporting threshold for negative-control abs CI high (not a hard gate
# that forces null scientific association to fail).
NEGATIVE_CONTROL_ABS_CI95_HIGH_MAX = 0.25
