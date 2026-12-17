"""Frozen T011-R1 correction specification. Do not change after inspecting results."""

from __future__ import annotations

from routerinterp.representations.t011.spec import (
    ANALYSIS_SEED,
    BOOTSTRAP_SEED,
    CHANCE_AUROC,
    END_OF_CORE_ITERATION,
    LOGISTIC_C_GRID,
    LOGISTIC_MAX_ITER,
    LOGISTIC_TOL,
    N_BOOTSTRAP,
    N_INNER_FOLDS,
    N_OUTER_FOLDS,
    N_PERMUTATIONS,
    PERMUTATION_SEED,
    REPORTING_ALPHA,
)

TASK_ID = "T011-R1"
TASK_LABEL = "T011-R1"
BASELINE = "66a9795b9fdcc84a4728fac8dda778bbaa40832a"
ORIGINAL_T011_COMMIT = "66a9795b9fdcc84a4728fac8dda778bbaa40832a"
ORIGINAL_EVIDENCE_DIRNAME = "t011"
EVIDENCE_DIRNAME = "t011_r1"
OUTER_FOLD_SEED = ANALYSIS_SEED
INNER_FOLD_SEED_STRIDE = 10007
N_WORKERS = 8
SOLVER_EQUIVALENCE_ATOL = 1e-8
PAID_MODAL_EXECUTION_AUTHORIZED = True
MODAL_RUN_ID = "T011-R1-modal-cpu-corrected-analysis"
MODAL_PLANNING_CEILING_USD = 30.0
MODAL_CPU_CONFIGS = (32, 64, 128)
MODAL_WORKER_CPU_CORES = 1.0
MODAL_WORKER_MEMORY_GIB = 2.0
MODAL_COORDINATOR_CPU_CORES = 4.0
MODAL_COORDINATOR_MEMORY_GIB = 8.0
MODAL_WORKER_TIMEOUT_SECONDS = 1800.0
MODAL_COORDINATOR_TIMEOUT_SECONDS = 86400.0
MODAL_STARTUP_TIMEOUT_SECONDS = 300.0
STOP_AT_CHECKPOINT_NAME = "STOP_AT_CHECKPOINT"
RESUME_ENV = "T011_R1_RESUME"
PAID_EXECUTE_ENV = "T011_R1_MODAL_PAID_EXECUTE"
SELECTED_MODAL_CORES = 128
PRESERVED_ITERATION0_SHA256 = (
    "278af81386e93b71b93391b81533983af082fac302a2b58305c1358b6ea1ebef"
)
MEASURED_SECONDS_PER_PERMUTATION = 218.4920432920335
PRIORITY_PRIMARY = ("desperation", "relaxation")
PRIORITY_DISCRIMINANT = "relaxation_versus_calmness"
AWAITING = "awaiting_corrected_computation"
ORIGINAL_CONTRASTS_AWAITING = (
    "fear_versus_other_affect",
    "desperation_versus_anxiety",
    "desperation_versus_fear",
    "desperation_versus_frustration",
    "relaxation_versus_anxiety",
    "relaxation_versus_frustration",
    "relaxation_versus_fear",
    "desperation_versus_primary_neutral",
    "relaxation_versus_primary_neutral",
    "session_provenance",
)

SPEC_NOTES = {
    "preserves_original_t011_results": True,
    "original_evidence": "execution_records/t011/",
    "corrected_priority_contrasts": [
        "desperation_versus_other_affect",
        "relaxation_versus_other_affect",
        "relaxation_versus_calmness",
    ],
    "awaiting_corrected_computation": list(ORIGINAL_CONTRASTS_AWAITING),
    "nested_cross_fitted_residualization": True,
    "outer_held_out_topics_excluded_from_nuisance_and_residualization": True,
    "identical_topic_folds_observed_and_permutation": True,
    "symmetric_hyperparameter_selection": True,
    "vocab_idf_standardization_inside_every_training_fold": True,
    "shared_outer_folds_for_paired_lexical_activation_comparisons": True,
    "paired_topic_clustered_auroc_difference_intervals": True,
    "solver_convergence_verified": True,
    "full_discovery_readout_probes_exported": True,
    "constructs_unchanged": True,
    "all_eight_iterations_reported": True,
    "reporting_alpha": REPORTING_ALPHA,
    "chance_auroc": CHANCE_AUROC,
    "end_of_core_iteration": END_OF_CORE_ITERATION,
    "n_outer_folds": N_OUTER_FOLDS,
    "n_inner_folds": N_INNER_FOLDS,
    "n_bootstrap": N_BOOTSTRAP,
    "n_permutations": N_PERMUTATIONS,
    "logistic_c_grid": list(LOGISTIC_C_GRID),
    "logistic_max_iter": LOGISTIC_MAX_ITER,
    "logistic_tol": LOGISTIC_TOL,
    "outer_fold_seed": OUTER_FOLD_SEED,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "permutation_seed": PERMUTATION_SEED,
    "n_workers": N_WORKERS,
    "paid_modal_execution_authorized": PAID_MODAL_EXECUTION_AUTHORIZED,
    "modal_run_id": MODAL_RUN_ID,
    "modal_planning_ceiling_usd": MODAL_PLANNING_CEILING_USD,
    "modal_cpu_configs": list(MODAL_CPU_CONFIGS),
    "selected_modal_cpu_cores": SELECTED_MODAL_CORES,
    "solver_equivalence_atol": SOLVER_EQUIVALENCE_ATOL,
    "feasibility_reporting": (
        "end_of_core independent-probe AUROC permutation p <= 0.05 "
        "and topic-clustered 95% CI lower bound > 0.5"
    ),
    "threshold_modified_after_results": False,
    "test_access": False,
    "t012": False,
    "causal_interventions": False,
}
