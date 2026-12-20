# IPR-03-R3 acceptance suite correspondence

Original suite: `execution_records/ipr_03_r3/audit_archive/evidence/test_ipr03_r2_readiness.py` (26 tests; preserved unchanged).

Replacement/supplementary suite: `tests/test_ipr03_r3_acceptance.py`.

| Original AT | Replacement | Correction |
|---|---|---|
| AT3a | `test_at3a_authorized_fresh_run_passes_runtime_gate_for_small_workload` | Lock path + selected_iteration supplied; measured rates for small workload |
| AT3b | `test_at3b_fresh_run_does_not_require_resume_authorization` | `__start__` excluded from resume requirement |
| AT5a | `test_at5a_primary_residualized_directions_exported` | Full 15-contrast union; primary residualized exports |
| AT5b | `test_at5b_discriminant_family_directions_exported` | Discriminant family exports |
| AT5c | `test_at5c_relaxation_versus_calmness_and_secondary_target` | Relaxation vs calmness + secondary targets |
| AT5d | `test_at5d_default_bootstrap_matches_frozen_pins` | Bootstrap pin 2000 |
| AT8 | `test_at8_input_integrity_refuses` | Manifest binding / corrupted input refusals |
| AT8b | `test_at8b_primary_neutral_excludes_denoising_neutrals` | Denoising neutrals excluded from primary-neutral |
| AT6a | `test_at6a_lexical_controls_are_distinct_and_not_the_class_direction` | Within-category controls; no class-mean blend |
| AT6b | `test_at6b_tied_lexical_scores_fail_loudly_not_random` | Tied/degenerate scores raise (no random substitute) |
| AT9a | `test_at9a_lock_with_placeholder_ensemble_hash_refused` | Placeholder ensemble hash refused |
| AT9b | `test_at9b_altered_and_resealed_lock_refused` | External digest pin; resealed alteration refused |
| AT9c | `test_at9c_identical_affect_and_discriminant_shift_is_not_pattern_specific` | Pattern uses natural target; identical shifts ≠ specificity |
| AT9d | `test_at9d_cpu_worker_requires_fn2_lock` | Mandatory F-N2 lock on CPU worker |
| AT7a | `test_at7a_launcher_and_worker_authorization_agree` | Launcher≡worker env agreement |
| AT7b | `test_at7b_r1_authorization_cannot_launch_r2` | No cross-task R1→R3 authorization |
| AT7c | `test_at7c_function_registration_applies_resource_spec` | Resource kwargs on R2/R3 Modal jobs |
| AT7d | `test_at7d_launch_path_has_lifecycle` | stop_and_verify / billing / retrieve on R2/R3 jobs |
| AT1 | `test_at1_pretrained_branch_runs_forward_passes` | Instrumented fixture; production loader; measured masses |
| AT2 | `test_at2_authorized_worker_refuses_synthetic_mode` | Synthetic refused when authorized |
| AT2b | `test_at2b_no_hardcoded_result_literals_in_production_paths` | Behavioral/literal scan without false positives on `chr(98)*64` |

Supplementary coverage in the same module: end-to-end CPU fixture runs through `cpu_analysis_worker`, integrity mutations, and GPU engineering refuse/synthetic isolation as required by the R3 contract.
