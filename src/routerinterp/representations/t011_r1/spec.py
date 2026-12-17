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
MODAL_VOLUME_NAME = "routerinterp-t011-r1"
MODAL_VOLUME_MOUNT = "/vol/t011_r1"
MODAL_DETACH = True
STOP_AT_CHECKPOINT_NAME = "STOP_AT_CHECKPOINT"
RESUME_ENV = "T011_R1_RESUME"
PAID_EXECUTE_ENV = "T011_R1_MODAL_PAID_EXECUTE"
SELECTED_MODAL_CORES = 128
PRESERVED_ITERATION0_SHA256 = (
    "278af81386e93b71b93391b81533983af082fac302a2b58305c1358b6ea1ebef"
)
PRESERVED_DESPERATION_ITERATION_SHA256 = {
    0: "278af81386e93b71b93391b81533983af082fac302a2b58305c1358b6ea1ebef",
    1: "c1ec7dd3cf9628fa9c91927213d724030a25fc8ba9db1daf6b0eff9492b9a155",
    2: "e13e58e390d1cdb889bcbf7d44fbfc72ed9331f62c674b08797b50bf64b97320",
    3: "bf9f807368b076e57f550263c9e5d40a6dd53e32cb96cfe0097acca07e224fe0",
    4: "564688d62e724a64b8482604c043d39abef8ba23f21da9fad47b37c7d23edc38",
    5: "ceb117d62bb26f4cbb2bcf7bbef52b20e4b308cdd57ada677120a58090182eb2",
    6: "4f54357fb7f4768638464d4efce7544952e794894f10a83c4073226c4885c938",
    7: "c45b611b29712af0cb75d699ab39883d9b685479a9b0191f713c016ad75152ed",
}
PRESERVED_RELAXATION_ITERATION_SHA256 = {
    0: "045816ada41ce66e6b4ea590fa1927a86f5311cc2ee036b9c25827addbbf1254",
    1: "78dfecf00a3033106b4678f8fba67382eee460bdaf26cf12a6558ed019d08051",
    2: "a75930c48cf94bfe6f995c5e095f6da10b8ab0d2f352635ce35a3d687ec49dcb",
    3: "9753b7e4ba9644334868486eff9dc7b8b144954d3fe3c03841fe25bfb8efb08e",
    4: "ce02923a4d6a420eb11ac2d7116ba41790f09652dc9faecc5b6072c19742754e",
    5: "8d59124e8778cd3bf1e23098752163013d299a963169d3903c8d429bb1a39cc9",
    6: "3bd05894f8797e11ddf081a362b2c2663e26c081a1c9bc44eb4585ad08332909",
    7: "12ebcd02b6b1b3b46e989b34e50e85aa808f0d38dfd89309923bc39e22fd38da",
}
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
