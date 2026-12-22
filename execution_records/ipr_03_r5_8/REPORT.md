# IPR-03-R5.8 — Durable Completion Reconciliation

Status: stopped with `stopped_aggregation_failure`. All 105 production statistical units and the logistic-probe supplement have durable results. Final aggregation failed the routing-integrity preflight, and no scientific artifact seal was produced. IPR-03 remains uncleared. This evidence is submitted for independent scientific audit.

## Execution identity

| Item | Value |
| --- | --- |
| Campaign | `IPR-03-R5_6-production` |
| Invocation | `IPR-03-R5_8-production-1` |
| Execution SHA | `3b0f3a92570fa4685facd0cfb211b56dcd23b7e2` |
| Implementation commit | `f656bfb4f899370eacc494ed91b403d70851ac9e` |
| Full validation at execution SHA | [run 51078322290](https://github.com/heyronith/routerinterp/actions/runs/51078322290), success |
| Fast validation at execution SHA | [run 51078323030](https://github.com/heyronith/routerinterp/actions/runs/51078323030), success |
| Modal application | `ap-XcLLninhmK36RTwGNH8MaT` |
| Orchestrator function call | `fc-01MAF1XADHWSGGN2R2XHD74TTA` |
| Final aggregation function call | `fc-01MAF5XJ99XW2JDJZS66P287D5` |
| Application created | 2026-12-22 08:18:47 CST |
| Application stopped | 2026-12-22 09:30:19 CST |

The execution SHA is recorded separately in `execution_identity.json`. Execution ran from the clean isolated worktree `/tmp/routerinterp-r58-execution`.

The owner authorized a maximum additional expenditure of $12.41553629, and principal-scientist pre-launch review passed. The authorization is recorded in `prelaunch/owner_authorization.json`.

The launch configuration retained eight concurrent CPU workers, each with 8 CPU cores and 32 GiB of memory. The orchestrator was configured as non-preemptible with a price multiplier of 3. The campaign was detached. No pilot, benchmark, or calibration was run.

## Stop

Final aggregation was assigned at 09:29:00 CST and finished at 09:30:15 CST. Its function call `fc-01MAF5XJ99XW2JDJZS66P287D5` finished with `call_status: failed` and `successful_return: false`. The campaign stopped with:

```text
final aggregation failed (scientific): PreflightError: routing integrity preflight failed: expert selection differs from frozen evidence: direction, direction_sha256, selection_sha256
```

The aggregation failure record classifies the failure as `scientific`, with exception type `PreflightError`. The failure occurred in `routing_integrity_preflight` before the aggregation summary and scientific artifact seal were written.

The recorded routing-integrity preflight reports:

| Check | Recorded result |
| --- | --- |
| Manifest records | 120 |
| Routing files present and verified | 120 |
| Retrospective routing hashes matching the frozen local audit | 120 of 120 |
| Existing routing traces unchanged during preflight | true |
| Frozen local audit file SHA-256 | `4c37192a4c2397363e29258fda4b8bb24e4f312b71b3feb2d1eb671741c20316`, matched |
| Frozen expert-selection file SHA-256 | `1ec48d7d197bde2180c333421f8c1dee60c61e821d7e475e5f52f7428a6f6e7b`, matched |
| Selected engineering expert | 4, matching the frozen selection |
| Mismatched selection fields | `direction`, `direction_sha256`, `selection_sha256` |
| Frozen direction SHA-256 | `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b` |
| Reproduced direction SHA-256 | `3ac953b14988aecd313cca9327e7bb7419c769e239019534491d552db5ab3776` |
| Frozen selection SHA-256 | `1ed52f5c22136d9635b2ba2b9dcc2b9e904d8c04b7b14208dfe1b0d02d6234ff` |
| Reproduced selection SHA-256 | `c9936d7ec1613817fa932d1c632c163f303b3fe5a4921d8086e490767c892a56` |

Every other compared selection field matched, including routing labels, trace hashes, candidates, selected support, and selection records. The preflight record does not store the reproduced direction vector. The available evidence does not establish why the reproduced direction differs from the frozen direction.

The orchestration state recorded no orchestrator restart and no infrastructure interruption. The orchestrator function call finished with status `done` and returned `stopped_aggregation_failure`.

The application log contains two messages: `Container terminated due to preemption. Your Function will be restarted with the same input.` Two worker claims record two entries for the same function call:

| Unit | Function call | Entries | Completion |
| --- | --- | ---: | --- |
| `calmness_versus_other_affect__iter_0` | `fc-01MAF3CF0AB3BHDDFK030AKH8Y` | 2 | completed |
| `anxiety_versus_other_affect__iter_7` | `fc-01MAF4TVH6Q8S4DZYK367PTEP5` | 2 | completed |

Each of these units has one function-call claim file and a verified completed result. The aggregation claim records one entry. The log lines do not identify the terminated containers, so their association with these two re-entered worker calls is an inference from the matching counts.

No retry was launched. Finalization recorded `launched_workers: false` and `automatic_retry: false`. The failure details are in `failure_timeline.json`.

## Termination

Finalization verified application `ap-XcLLninhmK36RTwGNH8MaT` as `STOPPED` at 2026-12-22 15:30:19 UTC. A recheck at 09:38:37 CST found the application stopped with 0 tasks, and the active container list was empty.

## Durable results

Retrieval copied 984 remote files. Retrieval integrity verification succeeded.

| Result | Count |
| --- | ---: |
| Required production statistical units | 105 |
| Production statistical units with durable results | 105 |
| Logistic-probe supplement with durable result | 1 |
| Preserved result directories | 55 |
| New results from R5.8 | 51 |
| Production statistical units without durable results | 0 |
| Statistical units with genuine residualized logistic probes | 105, including the probe supplied by the supplement for the accepted R5.4 unit |

All 278 files in the preserved R5.7 manifest match their archived SHA-256 values. All 106 durable result directories passed hash, binding and completion-record verification. Every result has binding SHA-256 `c1b8d49925077d322a493011fd3ec882942ceae8946135c956278722ecf580f0`. Every result other than the accepted R5.4 checkpoint passed genuine residualized logistic-probe validation. The accepted R5.4 checkpoint retains SHA-256 `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a`.

Result provenance by invocation:

| Invocation | Durable result directories |
| --- | ---: |
| `IPR-03-R5_3-production-1` | 1 |
| `IPR-03-R5_6-production-1` | 29 |
| `IPR-03-R5_7-production-1` | 25 |
| `IPR-03-R5_8-production-1` | 51 |

All 51 new results record execution SHA `3b0f3a92570fa4685facd0cfb211b56dcd23b7e2`. Their recorded runtimes ranged from 127.485 to 795.563 seconds, with a mean of 529.672 seconds.

Per-unit hashes, provenance and probe results are in `durable_unit_results.json`.

## Orchestration state

The final campaign state records 105 completed work items, 0 failed units, 0 pending units, 0 active units, and 0 units awaiting artifact visibility. The state-consistency record reports that these sets are disjoint. No artifact visibility timeout was recorded, and aggregation was not awaiting visibility. No visibility-wait record was written.

The campaign started 52 worker calls, comprising 51 unit calls and the aggregation call. The maximum number of active workers was 8. Expenditure accounting contains 52 calls: 46 from durable results discovered before function-call polling, 5 from function-call polling, and 1 from aggregation function-call polling.

## Incomplete acceptance

- Final aggregation failed the mandatory routing-integrity preflight.
- Aggregation wrote 214 partial direction-export files before the preflight failure: 108 JSON files and 106 `.npy` files.
- `summary.json`, `pipeline.json`, `genuine_residualized_logistic_probes.json`, `artifact_lock.json`, and the scientific artifact seal are absent.
- The final aggregation therefore did not meet the scientific acceptance criteria.

The repository ignores `*.npy` files. The 106 partial direction arrays remain in the retrieved local evidence and on the Modal volume. Their hashes are recorded in `artifact_hashes.json`, and they are not included in the Git commit.

## Expenditure

| Item | Amount |
| --- | ---: |
| R5.8 reservation | $12.41553629 |
| Modal billed CPU | $3.17793252 |
| Modal billed memory | $2.09292382 |
| R5.8 settled expenditure | $5.27085634 |
| Unused reservation released | $7.14467995 |
| R5.5, R5.6, R5.7 and R5.8 combined expenditure | $7.85532005 |
| Original cumulative ceiling | $15.00 |
| Project ledger consumed total after reconciliation | $37.58917160 |
| Project ledger reserved amount after reconciliation | $0.00 |
| Stage ledger committed total after reconciliation | $7.97430163 |

Both ledgers record R5.8 as settled at $5.27085634. The campaign state's expenditure estimate was $6.750461227561379. Reconciliation uses the Modal billing report for the application, retrieved at 09:38:37 CST. The billed amount was unchanged from the retrieval at 09:36:59 CST.

## Authorization

`RECOVERY_AUTHORIZED` and `RECOVERY_PAID_EXECUTION_AUTHORIZED` are disabled. `OWNER_LAUNCH_AUTHORIZATION_RECORDED` remains true as the historical record of the owner's authorization. A further invocation requires new authorization. The disabled state is recorded in `authorization_after_execution.json`.

The R5.8 test suite passed locally after authorization was disabled: 25 tests passed. The output is in `closeout_tests.txt`.

## Historical evidence

Previous execution evidence remains unchanged. No GPU execution, routing re-extraction, T013 work, or sealed-test access occurred.
