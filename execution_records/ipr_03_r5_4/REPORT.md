# IPR-03-R5.4 — First Production Analysis Execution

- Baseline: `c68a4e1336c197ad16d7f7f503eb0b7a57b86897`
- Execution SHA: `7c106a3ded7f9139695082fa11e8bedf85e1c280`
- Execution-SHA CI: https://github.com/heyronith/routerinterp/actions/runs/50880795788, success before launch
- Campaign: `IPR-03-R5_3-production`
- Invocation: `IPR-03-R5_3-production-1`
- Assigned chunk: `chunk_0000`, selected iteration 0
- Completed unit: `fear_versus_other_affect__iter_0`
- Modal app ID: `ap-u6WJsYClEh75OoUhqcAPXy`
- Function call ID: `fc-01MAD3R650T936PPCPZAZGPHDK`
- Modal production invocations: **1**
- Owner-authorized reservation: **$1.266048**
- Stable measured expenditure: **$0.11898158**
- Worker result: `ok: true`, assigned chunk completed
- Full 105-unit workload: **incomplete**, 1 completed and 104 remaining
- First-chunk authorization after execution: **disabled**
- IPR-03 gate: **NOT CLEARED**

## Pre-launch corrections

The pre-launch corrections were committed at `09f5d08312f4ac9b8a3697ee830b6f140ebf0924`, with CI success at https://github.com/heyronith/routerinterp/actions/runs/50864261129.

- Completed-unit timing is written beside its checkpoint as `checkpoints/chunk_<unit_id>.timing.json`. The timing record includes the checkpoint SHA-256, and loading rejects a checkpoint whose hash differs.
- Production artifacts record the execution SHA.
- The values stored under `residualized_probe` are labeled `residualized_direction_score_proxy`, with `genuine_residualized_logistic_probe: false` and `satisfies_residualized_logistic_probe_criterion: false`. The artifact separately records the genuine residualized logistic probe as `not_computed`.
- Authorization was restricted to invocation `IPR-03-R5_3-production-1`, campaign `IPR-03-R5_3-production`, chunk `chunk_0000` and selected iteration 0.

Restricted authorization was enabled at `a788ebc17764b664ef9c28e355427b5f12f53eeb`. The first CI attempt at that SHA, https://github.com/heyronith/routerinterp/actions/runs/50872873237, failed while downloading a tokenizer because Hugging Face returned HTTP 429. The failed jobs were rerun, and attempt 2 succeeded. The failed log is `execution_records/ipr_03_r5_4/ci/authorization_ci_50872873237_failed.txt`.

Two local launch attempts were refused before any Modal worker was created. The first omitted the authorization environment variables. The second was refused by the lifecycle CPU authorization check, which required the general CPU authorization flags. That second refusal reserved $1.266048 in the stage ledger. The unlaunched reservation was released. Evidence is in `execution_records/ipr_03_r5_4/preflight_refusals.json`, `execution_records/ipr_03_r5_4/launch_logs/` and `execution_records/ipr_03_r5_4/ledger/unlaunched_reservation_release.json`.

The lifecycle check was changed to accept the restricted first-chunk authorization at execution SHA `7c106a3ded7f9139695082fa11e8bedf85e1c280`. CI succeeded at that SHA before launch.

## Execution

Command:

```text
IPR03_R4_PAID_EXECUTE=1 IPR03_R5_4_PRODUCTION_EXECUTE=1 IPR03_R5_4_PRODUCTION_INVOCATION=IPR-03-R5_3-production-1 .venv/bin/python modal_jobs/ipr03_r5_stages.py --stage cpu_statistical_analysis --campaign-id IPR-03-R5_3-production --invocation-id IPR-03-R5_3-production-1 --assigned-chunk chunk_0000 --selected-iteration 0 --reservation-usd 1.266048
```

The launch was detached, with one container, zero automatic retries, 8 CPU cores, 32 GiB memory and a 7,200-second worker timeout. The launcher exited 0. `launch.json` records `detached: true`. The launcher standard output and standard error are archived in `execution_records/ipr_03_r5_4/launch_logs/`. Standard error is empty.

The lifecycle summary records `lifecycle_complete: true`, `monitor_ok: true`, `failure: null` and `verified_termination: true`. The function result records `ok: true`. The timeout safeguard did not stop the worker.

The expenditure monitor recorded no trips. Its last sample records elapsed time of 675.46 seconds and elapsed-time accrued cost of $0.11877341, below the $1.266048 ceiling.

## Termination

`stop_and_verify.json` records app `ap-u6WJsYClEh75OoUhqcAPXy`, matching app ID, state `STOPPED`, stopped at `2026-12-21 20:23:59.317561+00:00`, and `verified: true`.

The Modal app list after execution contains this app with state `stopped`, 0 tasks, created at `2026-12-21 14:12:34-06:00` and stopped at `2026-12-21 14:23:59-06:00`. The app log contains `Stopping app - user stopped from SDK.`

## Scientific results

The completed unit is `fear_versus_other_affect__iter_0`: contrast `fear_versus_other_affect`, n = 720, n_positive = 120, scientific eligibility `eligible`, `ok: true`.

| Quantity | Result |
| --- | ---: |
| Logistic probe AUROC | 0.9195972222222222 |
| TF-IDF AUROC | 0.9199861111111111 |
| Bag-of-words AUROC | 0.9198194444444444 |
| Direction AUROC | 0.8622222222222222 |
| Paired probe minus TF-IDF, observed difference | -0.00038888888888888307 |
| Paired probe minus TF-IDF, 95% CI | -0.031938194444444463 to 0.0310173611111111 |
| Paired probe minus bag-of-words, observed difference | -0.00022222222222223476 |
| Paired probe minus bag-of-words, 95% CI | -0.03150555555555553 to 0.03128298611111104 |
| Probe exceeds TF-IDF by the CI rule | false |
| Probe exceeds bag-of-words by the CI rule | false |
| Residualized direction held-out AUROC | 0.6618055555555555 |
| Residualized direction 95% CI | 0.6027812499999999 to 0.7189180555555555 |
| Residualized direction meets AC12 CI rule | true |
| Residualized direction permutation p-value | 0.004975124378109453 |
| Cosine of residualized direction versus frozen direction | 0.6441004259476358 |
| Length AUROC | 0.46455555555555555 |
| Residualized out-of-fold length-residual AUROC | 0.6613888888888889 |

Both paired comparisons used 2,000 bootstrap replicates. The permutation result used 200 permutations, with `n_ge: 0`. The statistical pins record `n_bootstrap: 2000` and `n_permutations: 200`. The checkpoint binding records the same counts.

Residualized direction SHA-256: `19429cd5e09677971f84573e77a2fac9f52c6cd30570ae340d981733097a52b4`. Frozen direction SHA-256: `bfdfcd5ca49f4e8ea295a49b9e76eedee68180fad39d6f9cdfe53819eefe3260`.

### Residualized direction score proxy

The artifact key `residualized_probe` has AUROC 0.6618055555555555 and method `residualized_direction_oof_as_probe`. It records:

- `result_kind`: `residualized_direction_score_proxy`
- `score_source`: `residualized_direction_out_of_fold_projection`
- `genuine_residualized_logistic_probe`: false
- `satisfies_residualized_logistic_probe_criterion`: false

The same labels appear under `residualized_direction_score_proxy`. `genuine_residualized_logistic_probe` records `computed: false`, `status: not_computed` and `criterion_satisfied: false`. No genuine residualized logistic probe was fitted. The proxy does not satisfy the residualized logistic-probe criterion.

A summary of the unit result is in `execution_records/ipr_03_r5_4/scientific_results/chunk_0000_unit_summary.json`. The complete unit result is in the unit checkpoint.

### Workload progress

`chunk_progress.json` records `ok: true`, `complete: false`, completed unit `fear_versus_other_affect__iter_0`, 104 missing units and status `incomplete_workload_not_exported_or_locked`. Direction export and artifact lock are both false. Completed statistical computations are recorded as preserved. `execution_chunk_0000.json` records `completed: true` for `chunk_0000`.

## Runtime

The completed unit took **650.0746792340001 seconds**, within the 3,600-second chunk limit.

The timing sidecar `checkpoints/chunk_fear_versus_other_affect__iter_0.timing.json` records that duration, `stored_alongside_checkpoint: true`, checkpoint SHA-256 `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a`, 2,000 bootstrap replicates, 200 permutations and the execution SHA. Reloading the sidecar with the checkpoint-hash check succeeded.

`production_runtime_measurement.json` records the same duration, the same checkpoint hash, source `first authorized production-analysis chunk`, and standalone calibration `cancelled`.

The stored `chunk_progress.json` chunk plan still records `runtime_measurement_pending: true` and null projections, and it places the remaining 104 units in `chunk_0001`. `execution_records/ipr_03_r5_4/derived_measured_chunk_plan.json` applies `measured_chunk_plan` locally to the archived duration. That derived plan has 22 chunks: the first chunk contains 1 unit, 20 later chunks contain 5 units each with projected duration 3,250.37 seconds, and the last chunk contains 4 units. The projected duration of all 105 units is 68,257.84 seconds, about 18.96 hours. At $0.633024 per hour, that duration corresponds to about $12.00. This derivation did not execute any chunk. Subsequent production chunks remain unauthorized.

## Execution identity

Execution SHA `7c106a3ded7f9139695082fa11e8bedf85e1c280` is recorded in:

- `launch_identity.json` and `app_identity.json`
- `campaign_identity.json`, within the scientific binding together with 2,000 bootstrap replicates, 200 permutations and selected iteration 0
- `invocations/IPR-03-R5_3-production-1.json`, with `resume: false`
- `chunk_progress.json`
- the unit checkpoint `checkpoints/chunk_fear_versus_other_affect__iter_0.json`
- the timing sidecar
- `production_runtime_measurement.json`

Campaign identity SHA-256: `d419b2a6301a06809e614e36b50f79701aee4f891b957841833e477636a3bfc6`. Checkpoint binding SHA-256: `c1b8d49925077d322a493011fd3ec882942ceae8946135c956278722ecf580f0`.

## Checkpoint hashes and artifact seal

| Retrieved file | SHA-256 |
| --- | --- |
| `artifact_seal.json` | `cd6535081455d13e1429723cec57e8dfbb5dc840e837ecb646d5a5fe31e6c2b1` |
| `campaign_identity.json` | `d0972cf4cd6de964e010eba24c36593340ec3ee5251a375e609978ccf3bb8978` |
| `checkpoints/checkpoint_manifest.json` | `edc5d1e28e62a8950c7cfe405b2afc44922b8bfc2a3a8f1d7b28f6811afd30ed` |
| `checkpoints/checkpoint_manifest.lock` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `checkpoints/chunk___start__.json` | `46a37914211a94ab3494796ad658d5ae4ad70eabc331980618a1131d4cf6af48` |
| `checkpoints/chunk_fear_versus_other_affect__iter_0.json` | `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a` |
| `checkpoints/chunk_fear_versus_other_affect__iter_0.timing.json` | `baabdabd1b24ff5f0bc060b54bb392b8937dc4cfe53816a5fdb0a700811e8247` |
| `checkpoints/execution_chunk_0000.json` | `61410a3e3bb5f5782eb7eef7750f18b6e476c6d8f3fa87376407cdc7e737da7b` |
| `checkpoints/r5_checkpoint_bindings.json` | `745a8e852bd1fdf2a24dc8e264203084959846dc9afb477e19b556cdc9fd4b89` |
| `chunk_progress.json` | `9564d1cc005680e8a0d0b4d3dc85513eae7454919d2e9905c49ea89edf1835f7` |
| `invocations/IPR-03-R5_3-production-1.json` | `a3d7e89da2bb90d0ed9e61238b09d8d5ac2203da88c27c5fbc7a823bd7e86ff6` |
| `production_runtime_measurement.json` | `ab616a71feb06c84b71fd27ec5e382dce94126f5daa0d96d8c63ff5682a3279b` |

Artifact verification returned `ok: true` and `seal_verified: true`. All 11 files listed in `artifact_seal.json` match their sealed SHA-256 values. The binding record for the unit checkpoint and for `execution_chunk_0000.json` matches the hashes above.

`.gitignore` excludes directories named `checkpoints/`. The retrieved checkpoint files were force-added so that the scientific checkpoint, timing sidecar, bindings and sealed checkpoint files are present in the repository at their retrieved paths. The hash inventory is `execution_records/ipr_03_r5_4/checkpoint_hashes.json`.

## Billing and ledgers

| Observation (UTC) | Measured cost |
| --- | ---: |
| Initial observation, provisional | $0.10855283 |
| Recheck 1, 20:24:34 | $0.11898158 |
| Recheck 2, 20:25:35 | $0.11898158 |
| Recheck 3, 20:26:35 | $0.11898158 |
| Recheck 4, 20:27:36 | $0.11898158 |

`billing_settlement.json` records `settled: true`, `final_reconciliation_allowed: true` and settled measured cost $0.11898158. The settled resource costs are CPU $0.07096914 and memory $0.04801244. The settled cost is within the $1.266048 reservation.

The stage ledger records invocation `IPR-03-R5_3-production-1` as settled at $0.11898158, with `committed_usd` $0.11898158 and stage ceiling $25.

The project ledger records $0.11898158 for `IPR-03-R5_3-production-1`. Its $1.266048 reservation is released, outstanding reservations are $0, and the consumed total is $29.73385155, previously $29.61486997. The project and stage amounts agree. Snapshots and `reconciliation.json` are in `execution_records/ipr_03_r5_4/ledger/`. `results/budget_ledger.json` is excluded from version control, so its reconciled state is archived in that directory.

`r5_lifecycle_status.json` still records `billing_status: provisional` from the initial lifecycle. The later settlement record is the settled billing evidence.

## Authorization

After execution, `FIRST_PRODUCTION_CHUNK_AUTHORIZED` and `FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED` were set to false. With the authorization environment variables set, `first_production_chunk_permitted` returns false for the first invocation, and the lifecycle CPU authorization check refuses with `IPR-03-R4 CPU analysis launch refused: not authorized`. General paid execution, CPU analysis, GPU engineering and hardware benchmark authorization remain false.

The post-execution state is in `execution_records/ipr_03_r5_4/authorization_disabled.json`. The authorization record used at launch remains in `execution_records/ipr_03_r5_4/authorization.json`.

## Acceptance

The local suite after execution and authorization disabling passed 1,116 tests, with 0 failures and 3 skipped. Results are in `execution_records/ipr_03_r5_4/acceptance/pytest_after_execution.txt` and `pytest_after_execution.xml`. `ruff check` passed.

The ledger assertion in `tests/test_ipr03_r5_1_corrections.py` now includes the recorded production charge, limited to the $1.266048 reservation.

The local suite rewrote historical files under `execution_records/t005s2b_r2/` and `execution_records/t012/`, including timestamps, commit identifiers and synthetic verification values. Those files were restored to their committed contents at `7c106a3ded7f9139695082fa11e8bedf85e1c280` before the evidence commit.

## Evidence paths

- `execution_records/ipr_03_r5_4/lifecycle/cpu_statistical_analysis/IPR-03-R5_3-production/IPR-03-R5_3-production-1/`
- `execution_records/ipr_03_r5_4/lifecycle/cpu_statistical_analysis/IPR-03-R5_3-production/IPR-03-R5_3-production-1/retrieved/IPR-03-R5_3-production/`
- `execution_records/ipr_03_r5_4/scientific_results/chunk_0000_unit_summary.json`
- `execution_records/ipr_03_r5_4/checkpoint_hashes.json`
- `execution_records/ipr_03_r5_4/derived_measured_chunk_plan.json`
- `execution_records/ipr_03_r5_4/launch_logs/`
- `execution_records/ipr_03_r5_4/ledger/`
- `execution_records/ipr_03_r5_4/authorization_disabled.json`
- `execution_records/ipr_03_r5_1/stage_budgets/cpu_statistical_analysis.json`

## Unresolved findings

- The genuine residualized logistic probe was not computed. The residualized direction score proxy does not satisfy the residualized logistic-probe criterion.
- For `fear_versus_other_affect__iter_0`, the logistic probe AUROC is 0.9195972222222222, TF-IDF AUROC is 0.9199861111111111 and bag-of-words AUROC is 0.9198194444444444. The paired confidence intervals for probe minus TF-IDF and probe minus bag-of-words include zero, and both exceedance flags are false.
- The production workload is incomplete: 1 of 105 units is complete. Direction export and artifact locking have not occurred.
- The archived chunk plan in `chunk_progress.json` retains `runtime_measurement_pending: true`, null projections and all 104 remaining units in `chunk_0001`. The locally derived measured plan divides the workload into 22 chunks. Subsequent chunks have not been authorized or executed.
- Two local launch attempts were refused before Modal execution. The second created a stage-ledger reservation, which was released before the executed invocation.
- The first CI attempt for authorization commit `a788ebc17764b664ef9c28e355427b5f12f53eeb` failed on an HTTP 429 tokenizer download. The rerun succeeded.
- The local test suite rewrites historical T005-S2-B-R2 and T012 evidence files. Those changes were restored before committing.
- The R5.2 Modal routing-trace audit remains recorded as failed. The principal scientist accepted supplementary trace-integrity evidence.
- No standalone calibration, subsequent production chunk, GPU execution, T013 or sealed-test access was performed.
- IPR-03 remains uncleared. This report is submitted for principal-scientist audit.
