"""T012-C statistical integrity correction protocol (prep; no paid run)."""

from __future__ import annotations

from routerinterp.representations.t012 import spec as _t012b_spec

T012B_ACCEPTANCE = _t012b_spec.ACCEPTANCE
T012B_CLAIM_BOUNDARIES = _t012b_spec.CLAIM_BOUNDARIES
COMBINED_MAXIMUM_USD = _t012b_spec.COMBINED_MAXIMUM_USD
CONTRASTS = _t012b_spec.CONTRASTS
CONTROL_DIRECTION_SEED = _t012b_spec.CONTROL_DIRECTION_SEED
EVIDENCE_DIRNAME = _t012b_spec.EVIDENCE_DIRNAME
N_BOOTSTRAP = _t012b_spec.N_BOOTSTRAP
N_EXPERTS_HUGINN = _t012b_spec.N_EXPERTS_HUGINN
N_ROUTING_SITES = _t012b_spec.N_ROUTING_SITES
PRODUCTION_DIRNAME = _t012b_spec.PRODUCTION_DIRNAME
PROJECTED_ANALYSIS_CPU_ENVELOPE_USD = _t012b_spec.PROJECTED_ANALYSIS_CPU_ENVELOPE_USD
ROUTING_WINDOW_LAYERS = _t012b_spec.ROUTING_WINDOW_LAYERS
SAMPLE_SEED = _t012b_spec.SAMPLE_SEED
TOP_K = _t012b_spec.TOP_K

TASK_ID = "T012-C"
TASK_LABEL = "T012-C — Statistical Integrity Correction"
PARENT_TASK_ID = "T012-B"
BASELINE = "4b523e2f95402a0935a61a35ed96421beeb46feb"
CORRECTION_DIRNAME = "t012_c"
ORIGINAL_MODAL_DIRNAME = "original_modal_analyze"
CORRECTED_PREP_DIRNAME = "corrected_analysis_prep"

# Auth — remain False; intensive corrected analysis awaits owner authorization
CPU_CORRECTED_ANALYSIS_AUTHORIZED = False
PAID_EXECUTION_AUTHORIZED = False
CPU_ANALYSIS_EXECUTE_ENV = "T012_C_CPU_ANALYSIS_EXECUTE"
PAID_EXECUTE_ENV = "T012_C_PAID_EXECUTE"
AUTH_PROPAGATION_ENV = "T012_C_AUTH_TOKEN"
ANALYSIS_CPU_APP_NAME = "routerinterp-t012-c-cpu-corrected-analysis"
ROUTING_ANALYSIS_RUN_ID = "T012-C-corrected-observational-analysis"

# Reuse frozen routing extraction; no GPU
GPU_REEXTRACTION_AUTHORIZED = False
REUSE_ROUTING_VOLUME_REMOTE = "t012/T012-B-routing-extraction-pilot"
REUSE_ROUTING_APP_ID = "ap-7iXp07PgHgMVp2I3vDSQad"

N_RANDOM_ENSEMBLE = 8
N_SEMANTIC_ENSEMBLE = 8
TFIDF_N_PCS = 8
ALPHA = 0.05

# Primary multiplicity family: all prescribed contrasts × all routing layers
PRIMARY_FAMILY = tuple(
    (c, int(layer)) for c in CONTRASTS for layer in ROUTING_WINDOW_LAYERS
)
# 3 contrasts × 3 layers = 9
N_PRIMARY_TESTS = len(PRIMARY_FAMILY)

STATISTICAL_AMENDMENT = {
    "id": "T012-C-STAT-01",
    "preserves_t012_b_artifacts": True,
    "retired": (
        "pseudo_p_holm_bonferroni_on_ci_exclude_zero",
        "T012-B-MULT-01_post_hoc_pseudo_p_0_01_patch",
    ),
    "rationale": (
        "T012-B Modal analysis used stand-in pseudo-p values (0.049) for "
        "CI-exclude-zero tests, making Holm incapable of rejecting any test "
        "when family_size≥3 even if every layer CI excluded 0. A post-hoc "
        "patch to pseudo_p=0.01 was applied after retrieve and is not a "
        "valid multiplicity procedure. T012-C retires all pseudo-p methods."
    ),
    "replacement_inference": {
        "association_point_and_ci": (
            "topic_clustered_tie_aware_spearman_with_percentile_bootstrap_ci"
        ),
        "null_hypothesis": "H0: Spearman ρ = 0",
        "bootstrap_p_value": (
            "two_sided_percentile_p = 2 * min(P*(ρ*≤0), P*(ρ*≥0)) "
            "with floor 1/(B+1); ρ* from topic-clustered bootstrap "
            "replicates of the same estimand"
        ),
        "multiplicity": {
            "family": "prescribed_contrasts_x_routing_layers",
            "family_size": N_PRIMARY_TESTS,
            "method": "holm_bonferroni_on_bootstrap_p_values",
            "alpha": ALPHA,
            "reporting": (
                "report unadjusted per-(contrast,layer) CI + bootstrap p; "
                "Holm-adjusted p; median-across-layers per contrast; "
                "discriminant-pattern and temporal diagnostics separately "
                "(not in primary Holm family)"
            ),
        },
    },
    "scope_expansion_vs_t012_b_modal": {
        "contrasts": "all three PRESCRIBED_CONTRASTS (Modal analyzed one)",
        "layers": "all three layers 8–10",
        "ensembles": "full covariance-matched and isotropic ensembles",
        "confounders": (
            "lexical_tfidf_pc_residualization",
            "previous_routing_tvd_residualization",
            "recurrence_depth_sign_consistency",
            "semantic_non_affect_pca_ensemble",
        ),
        "discriminant_pattern": (
            "explicit pass/fail vs cosine_max=0.95; failures not suppressed"
        ),
        "temporal_diagnostics": (
            "same_iteration and reverse-lag reported; not negative controls"
        ),
    },
}

ACCEPTANCE = {
    **T012B_ACCEPTANCE,
    "multiplicity": STATISTICAL_AMENDMENT["replacement_inference"]["multiplicity"],
    "require_all_prescribed_contrasts": True,
    "require_full_direction_ensembles": True,
    "require_confounding_adjustments": True,
    "require_discriminant_failure_reported": True,
    "require_temporal_diagnostics_reported": True,
    "forbid_pseudo_p_multiplicity": True,
    "reuse_existing_routing_traces": True,
    "forbid_gpu_reextraction": True,
}

CLAIM_BOUNDARIES = {
    **T012B_CLAIM_BOUNDARIES,
    "t012_c_scope": (
        "Statistical integrity correction and corrected-analysis preparation "
        "only until owner-authorized Modal CPU re-analysis."
    ),
    "does_not_establish": T012B_CLAIM_BOUNDARIES["does_not_establish"]
    + (
        "T012-C prep does not replace T012-B technical visibility evidence.",
        "Corrected positive-association claims await authorized Modal CPU run.",
    ),
}

# Re-export commonly used pins
__all__ = [
    "TASK_ID",
    "TASK_LABEL",
    "BASELINE",
    "STATISTICAL_AMENDMENT",
    "ACCEPTANCE",
    "CLAIM_BOUNDARIES",
    "PRIMARY_FAMILY",
    "N_PRIMARY_TESTS",
    "N_BOOTSTRAP",
    "N_RANDOM_ENSEMBLE",
    "N_SEMANTIC_ENSEMBLE",
    "CONTRASTS",
    "ROUTING_WINDOW_LAYERS",
    "CPU_CORRECTED_ANALYSIS_AUTHORIZED",
    "PAID_EXECUTION_AUTHORIZED",
    "GPU_REEXTRACTION_AUTHORIZED",
    "PROJECTED_ANALYSIS_CPU_ENVELOPE_USD",
    "COMBINED_MAXIMUM_USD",
    "EVIDENCE_DIRNAME",
    "PRODUCTION_DIRNAME",
    "CORRECTION_DIRNAME",
    "SAMPLE_SEED",
    "CONTROL_DIRECTION_SEED",
    "N_EXPERTS_HUGINN",
    "TOP_K",
    "N_ROUTING_SITES",
    "ALPHA",
    "TFIDF_N_PCS",
    "REUSE_ROUTING_VOLUME_REMOTE",
    "ANALYSIS_CPU_APP_NAME",
    "ROUTING_ANALYSIS_RUN_ID",
    "CPU_ANALYSIS_EXECUTE_ENV",
    "PAID_EXECUTE_ENV",
    "AUTH_PROPAGATION_ENV",
    "ORIGINAL_MODAL_DIRNAME",
    "CORRECTED_PREP_DIRNAME",
]
