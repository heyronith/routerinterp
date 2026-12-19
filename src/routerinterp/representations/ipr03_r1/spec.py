"""Frozen IPR-03-R1 pins. Paid execution remains off until owner authorization."""

from __future__ import annotations

from routerinterp.representations.t011.spec import END_OF_CORE_ITERATION
from routerinterp.representations.t011_r1.spec import (
    BOOTSTRAP_SEED,
    INNER_FOLD_SEED_STRIDE,
    LOGISTIC_C_GRID,
    N_BOOTSTRAP,
    N_INNER_FOLDS,
    N_OUTER_FOLDS,
    N_PERMUTATIONS,
    OUTER_FOLD_SEED,
    PERMUTATION_SEED,
)

TASK_ID = "IPR-03-R1"
TASK_LABEL = "IPR-03-R1 — Integrated Pre-Causal Remediation"
BASELINE = "afc817063b867b93dead2c6c1bab06653cf004c0"
IPR03_REVIEW_PATH = "reviews/IPR-03.md"
EVIDENCE_DIRNAME = "ipr_03_r1"

# Authorization — preparation only ($0)
PAID_EXECUTION_AUTHORIZED = False
CPU_ANALYSIS_AUTHORIZED = False
GPU_ENGINEERING_AUTHORIZED = False
PAID_EXECUTE_ENV = "IPR03_R1_PAID_EXECUTE"
CPU_ANALYSIS_EXECUTE_ENV = "IPR03_R1_CPU_ANALYSIS_EXECUTE"
GPU_ENGINEERING_EXECUTE_ENV = "IPR03_R1_GPU_ENGINEERING_EXECUTE"

# Intervenable iterations (need ≥2 subsequent core iterations; LOOP_TIMES=8 → t≤5)
INTERVENABLE_ITERATIONS = (0, 1, 2, 3, 4, 5)
REPORT_ALSO_ITERATION = (7,)  # historical end-of-core; not intervenable
ANALYSIS_ITERATIONS = INTERVENABLE_ITERATIONS + REPORT_ALSO_ITERATION

# Nine missing corrected contrasts (AC2.1); session_provenance is audit, not contrast
MISSING_CONTRASTS = (
    "fear_versus_other_affect",
    "desperation_versus_anxiety",
    "desperation_versus_fear",
    "desperation_versus_frustration",
    "relaxation_versus_anxiety",
    "relaxation_versus_frustration",
    "relaxation_versus_fear",
    "desperation_versus_primary_neutral",
    "relaxation_versus_primary_neutral",
)
DISCRIMINANT_DIRECTION_FAMILIES = (
    "calmness",
    "frustration",
    "anxiety",
    "fear",
)
PRIMARY_CONSTRUCTS = ("desperation", "relaxation")
N_LEXICAL_CONTROL_DIRECTIONS = 32
N_PERMUTATIONS_MIN = 200
N_ISOTROPIC_CONTROLS_P2F1 = 32
P2F1_MIN_PROMPTS = 8
P2F1_MIN_DOSES = 3
REALIZED_NORM_RATIO_MIN = 0.95
REALIZED_COSINE_MIN = 0.95

# Token policy lock (AC3.1) — research-lead decision for IPR-03-R1
TOKEN_POLICY = "last_story_token"
TOKEN_POLICY_RATIONALE = (
    "All T011/T012 direction, natural-range, routing and correspondence "
    "measurements used last-token only. Lock last_story_token as primary for "
    "directions, intervention, natural ranges, routing and natural correspondence."
)

# Resource envelopes (justified separately; paid run not authorized)
ENVELOPE_CPU_ANALYSIS_USD = 25.0
ENVELOPE_HARDWARE_BENCHMARK_USD = 3.0
ENVELOPE_GPU_ENGINEERING_USD = 15.0
FUNCTION_TIMEOUT_SECONDS = 7200.0
RUNTIME_TIMEOUT_FRACTION_MAX = 0.50  # F8(i): projected ≤ 50% of timeout
BATCH_SIZE = 1  # B=1 unless batch invariance demonstrated

# Reuse T011-R1 statistical pins
STAT_PINS = {
    "outer_fold_seed": OUTER_FOLD_SEED,
    "inner_fold_seed_stride": INNER_FOLD_SEED_STRIDE,
    "n_outer_folds": N_OUTER_FOLDS,
    "n_inner_folds": N_INNER_FOLDS,
    "logistic_c_grid": list(LOGISTIC_C_GRID),
    "n_bootstrap": N_BOOTSTRAP,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "n_permutations": N_PERMUTATIONS,
    "permutation_seed": PERMUTATION_SEED,
    "end_of_core_iteration_historical": END_OF_CORE_ITERATION,
    "intervenable_iterations": list(INTERVENABLE_ITERATIONS),
}

CLAIM_NARROWING = {
    "relaxation_default_label": "low-arousal positive affect",
    "desperation_default_label": "desperation-associated negative affect",
    "rule": (
        "Affect-specific H1 language only if residualized direction meets "
        "AC1.2 (CI lower > 0.5 and permutation p ≤ 0.05) at selected "
        "intervention iteration against required discriminants (AC2.3)."
    ),
    "residualization_alone_insufficient": True,
}

FUTURE_BINDINGS = {
    "F5_a_clamp_coverage": {"deadline": "T014", "also": "T015"},
    "F5_b_replay_fidelity_fn3": {"deadline": "T016_lock"},
    "F5_c_h3_readout_orthogonalization": {"deadline": "T017_lock"},
    "F5_d_attention_frozen_variant": {"deadline": "T014"},
    "F7_iv_human_validation_or_source_labelled": {"deadline": "T017_lock"},
    "F10_reproducibility_scope": {"deadline": "advisory", "register": True},
    "F11_natural_value_patching": {"deadline": "advisory", "register": True},
    "F12_steermoe_expert_contrasts": {"deadline": "advisory", "register": True},
    "F13_pilot_power_validation_topics": {"deadline": "advisory", "register": True},
}
