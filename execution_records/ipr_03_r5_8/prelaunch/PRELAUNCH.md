# IPR-03-R5.8 — Durable Completion Reconciliation

Status: owner authorization for R5.8 execution with a maximum additional expenditure of $12.41553629 is recorded in `owner_authorization.json`. The owner reported that principal-scientist pre-launch review passed. Launch requires successful full validation at the authorized execution SHA.

## Identity

| Item | Value |
| --- | --- |
| Baseline | `260fe0b21ae24548798c940eacd6f0d62555a175` |
| Scientific campaign | `IPR-03-R5_6-production` |
| New invocation | `IPR-03-R5_8-production-1` |
| Remote output | `ipr03_r5_8/cpu_statistical_analysis/IPR-03-R5_6-production` |
| Preserved invocation | `IPR-03-R5_7-production-1` |
| Preserved execution SHA | `5b929a4d4a5d7cc655d07669a7d9452c307cf990` |
| Modal application name | `routerinterp-ipr03-r5-8-durable-completion-reconciliation` |

The remote output is separate from the historical R5.7 output. Preserved result and completion files retain their original invocation IDs and execution SHAs.

## Preserved results

`preserved_r5_7_manifest.json` lists 278 files from the retrieved R5.7 output and their SHA-256 hashes. Each source file matches `execution_records/ipr_03_r5_7/artifact_hashes.json`, whose SHA-256 is `40bcfcdb82a51c6638f01d9c61d59e9b6a116df0c6e36d76833c164251353828`.

The preserved set contains 54 statistical units, including the accepted R5.4 unit `fear_versus_other_affect__iter_0` and the R5.7 result for `desperation_versus_primary_neutral__iter_0`, plus the separate logistic-probe supplement. Scientific files are copied byte-for-byte. Historical R5.7 lifecycle files are copied under `lifecycle/preserved_r5_7/`, so stale assignments and the stopped orchestration state are not used for scheduling.

Before reuse, preserved files are checked against their archived hashes. Each unit is also checked against its completion-record result hash, scientific binding, completion status and genuine residualized logistic-probe requirements. These checks are repeated when durable results are read.

Outstanding work is reconstructed from verified durable results. The durable results leave 51 outstanding units, matching the outstanding list in the R5.7 evidence.

## Artifact visibility

R5.7 stopped because the worker for `desperation_versus_primary_neutral__iter_0` returned `ok: true` with result SHA-256 `9110e082cd5ba5af9f13c7cbeadf5b9ffb941b2bb6667d5e195b1f156e2ff59f`, while its completion record was not visible to the orchestrator. The completion was listed in orchestration state about 20 seconds later.

R5.8 handles that sequence as follows:

- When a worker returns successfully and its completion artifacts are not yet visible, the unit enters the persistent state `awaiting_artifact_visibility`. The state is stored in campaign state and in `lifecycle/artifact_visibility/<unit_id>.json`.
- The orchestrator reloads the Modal volume and checks for the expected artifacts on each polling cycle, for up to 300 seconds from the start of the wait.
- A visible artifact is accepted only when its result hash and completion-record hash match the worker-returned SHA-256, and its scientific binding and completion record pass verification.
- A unit awaiting artifact visibility is excluded from pending and active work and is not scheduled again.
- Unrelated eligible units continue to be scheduled while a unit awaits visibility, within the limit of eight concurrent workers and the expenditure limit. A unit awaiting visibility does not occupy a worker slot because its worker has returned.
- If the artifact remains invisible for 300 seconds, the campaign stops with `stopped_artifact_visibility_timeout` and failure class `artifact_visibility_timeout`. This status is separate from `stopped_worker_failure`.
- A visible artifact that fails hash, binding or completion-record validation stops the campaign with `stopped_checkpoint_corruption`.
- An orchestrator restart restores the persisted visibility wait and its original deadline.

Final aggregation uses the same visibility wait. A successful aggregation return does not mark the campaign complete. Completion requires a verified scientific artifact seal whose summary records 105 units, 105 genuine residualized logistic probes and the scientific binding.

Completed, pending, active, failed and awaiting sets are kept disjoint. A unit with a verified durable result is removed from the failed set.

Expenditure accounting records each completed worker call once, including calls whose durable results are discovered before function-call polling.

## Execution configuration

- Eight standard CPU workers, each with 8 CPU cores and 32 GiB RAM.
- Only the orchestrator uses `nonpreemptible=True`. Modal SDK 1.7.0 accepts this setting.
- The orchestrator cost estimate uses the threefold CPU and memory price multiplier.
- Statistical methods, deterministic seeds, 2,000 bootstrap replicates, 200 permutations, genuine residualized logistic probes and runtime pins are unchanged.
- No pilot, standalone benchmark or calibration is repeated.
- Scientific computation failures are not retried automatically.

## Budget

| Item | Amount |
| --- | ---: |
| Original cumulative ceiling | $15.00 |
| R5.5 settled expenditure | $0.00042182 |
| R5.6 settled expenditure | $1.71346372 |
| R5.7 settled expenditure | $0.87057817 |
| Maximum proposed additional R5.8 expenditure | $12.41553629 |

Projected R5.8 cost for 51 units and final aggregation, including the orchestrator multiplier:

| Unit-duration assumption | Projected cost |
| --- | ---: |
| Observed R5.7 mean, 151.453 seconds | $1.614624 |
| Mean of all 54 completed statistical units, 238.234 seconds | $2.421976 |
| Accepted R5.4 duration, 650.075 seconds | $6.253449 |
| Observed maximum, 938.433 seconds | $8.936130 |

## Tests

`reconciliation_tests.txt` records 24 passing R5.8 tests. They cover:

- reproduction of the R5.7 delayed-visibility sequence after a successful function return;
- eventual visibility;
- visibility timeout;
- corrupted artifacts, including hash, binding and completion-record failures;
- restart during visibility polling;
- concurrent completions;
- delayed aggregation-seal visibility, aggregation visibility timeout and a corrupted aggregation seal;
- preservation of all 54 statistical units and the supplement;
- reconstruction of the 51 outstanding units;
- expenditure accounting for results discovered before function-call polling;
- refusal of launch without owner authorization;
- nonpreemptible orchestrator configuration and remote image import.

## Launch

Launch requires successful full validation at the exact authorized execution SHA and the other pre-launch checks. Owner authorization is recorded. R5.7 paid authorization remains disabled.
