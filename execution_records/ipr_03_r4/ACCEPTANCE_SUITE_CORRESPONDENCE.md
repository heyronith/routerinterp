# IPR-03-R4 acceptance suite correspondence

## Source of truth

- **Active CI gate:** `tests/test_ipr03_r4_acceptance.py`
- **Original independent audit suite (preserved unchanged):**
  `execution_records/ipr_03_r3/audit_archive/evidence/test_ipr03_r2_readiness.py`
- **Superseded weakened R3 suite:** `tests/test_ipr03_r3_acceptance.py` (skipped in CI)

## Corrections vs original audit ATs

| Original AT | R4 test | Correction (stronger or clarifying) |
|---|---|---|
| AT1 | `test_at1_pretrained_branch_runs_forward_passes` | Requires `EngineeringModel.run_abcd_pack`; refuses payload `expert_mass_by_dose` / reinjection norms; asserts `n_engineering_packs ≥ 8×3×33` and `n_condition_forwards ≥ 8×3×33×4`. Added weight-mutation test. |
| AT2 | `test_at2_*` | Unchanged refuse-synthetic; added refuse caller-supplied masses. |
| AT2b | `test_at2b_*` | Scans `ipr03_r2` **and** `ipr03_r4`. |
| AT3a | `test_at3a_*` | Gate uses **measured** rates for submitted workload; **no** `fixture_workload_gate_relaxed`. |
| AT3b | `test_at3b_*` | `__start__` still excluded from resume requirement. |
| AT5a–d | same names | Full 15-contrast union; committed manifest required; bootstrap pin 2000. |
| AT6a–b | same | Within-category; ties raise. |
| AT7a–b | same | R4 env pins; R1 cannot authorize R4. |
| AT7c | R4 modal jobs | Resource kwargs on **R4** Path-C / CPU jobs. |
| AT7d | `test_at7d_*` | Requires real `execute_lifecycle` + `stop_and_verify_by_app_id` / `poll_function_call` imports — not string-only placeholders. E2E with mocked Modal. |
| AT8 / AT8b | same + `test_at8_missing_manifest_refused` | Manifest + text/activation hashes + category counts mandatory. |
| AT9a–d | same | Committed external digest pin via `ipr03_r4/pins.py`. |

## Behavioral additions (R4-only)

- `test_b3_no_fixture_workload_gate_relaxed`
- `test_at7d_lifecycle_e2e_with_mocked_modal`
- `test_benchmark_entrypoints_exist_and_refuse_unauthorized`
- `test_retired_r2_r3_launchers_refuse`
- `test_at1_weight_change_changes_abcd_masses`
