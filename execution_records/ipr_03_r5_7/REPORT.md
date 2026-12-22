# IPR-03-R5.7 — Preemption-Resilient Production Completion

Status: stopped with `stopped_worker_failure`. The scientific workload is incomplete. IPR-03 remains uncleared. This evidence is submitted for independent scientific audit.

## Execution identity

| Item | Value |
| --- | --- |
| Campaign | `IPR-03-R5_6-production` |
| Invocation | `IPR-03-R5_7-production-1` |
| Execution SHA | `5b929a4d4a5d7cc655d07669a7d9452c307cf990` |
| Full validation at execution SHA | [run 51005509217](https://github.com/heyronith/routerinterp/actions/runs/51005509217), success |
| Fast validation at execution SHA | [run 51005509379](https://github.com/heyronith/routerinterp/actions/runs/51005509379), success |
| Modal application | `ap-2CNB87fzwbYciZRxcIe0mQ` |
| Orchestrator function call | `fc-01MAECNYPDAR6DBS4T6N2E06RV` |
| Application created | 2026-12-22 02:07:45 CST |
| Application stopped | 2026-12-22 02:19:17 CST |
| Preserved R5.6 execution SHA | `a9e74480180572a8d66b997b278229b6a5bbe069` |

The execution SHA is recorded separately in `execution_identity.json`. Execution ran from the clean isolated worktree `/tmp/routerinterp-r57-execution`.

The owner authorized a maximum additional expenditure of $13.28611446. The authorization is recorded in `prelaunch/owner_authorization.json`.

## Stop

The campaign stopped at 02:17:02 CST with:

```text
worker failure for desperation_versus_primary_neutral__iter_0: worker returned without a durable completion record
```

The orchestration state classified this as `failure_class: scientific`.

The retrieved records show that this unit completed successfully:

- Its completion record has `completed_at_unix` corresponding to 02:16:58.357 CST, `ok: true`, and status `completed`.
- Its result SHA-256 is `9110e082cd5ba5af9f13c7cbeadf5b9ffb941b2bb6667d5e195b1f156e2ff59f`, matching the result file.
- Function call `fc-01MAED1RM6T8Y8N131SKS9XZYT` returned `ok: true` with the same result SHA-256.
- No failure record exists for the unit.
- The worker claim records one entry for this function call.
- At 02:17:02 CST, the orchestration state listed the unit as failed and did not list it as completed.
- At 02:17:22 CST, the orchestration state listed the unit as completed while retaining it as failed.

The orchestrator therefore stopped after a successful worker returned, while the unit's durable completion was not visible to its completion check. The completion became visible in orchestration state about 20 seconds later. This sequence is consistent with delayed visibility of the committed result on the Modal volume. The available records do not independently establish the storage-level cause.

The orchestrator function call finished with status `done` and returned the stopped campaign status. It did not fail from preemption. No orchestrator restart was recorded. No infrastructure interruption was recorded.

No retry was launched. Finalization recorded `launched_workers: false` and `automatic_retry: false`. The timeline is in `failure_timeline.json`.

## Termination

Finalization verified application `ap-2CNB87fzwbYciZRxcIe0mQ` as `STOPPED` at 2026-12-22 08:19:17 UTC. The application list reports `stopped` with 0 tasks. The active container list is empty. The application log contains `Stopping app - user stopped from SDK.`

## Durable results

Retrieval copied 278 remote files. Retrieval integrity verification succeeded.

| Result | Count |
| --- | ---: |
| Required production statistical units | 105 |
| Production statistical units with durable results | 54 |
| Logistic-probe supplement with durable result | 1 |
| Preserved result directories from R5.6 and R5.4 | 30 |
| New results from R5.7 | 25 |
| Production statistical units without durable results | 51 |

All 29 previously completed statistical units and the logistic-probe supplement remain unchanged against the archived R5.6 hashes.

All durable results passed hash, binding and completion-record verification. Every result other than the accepted R5.4 checkpoint passed genuine residualized logistic-probe validation. The accepted R5.4 checkpoint retains SHA-256 `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a`, and its probe is supplied by the preserved supplement.

Per-unit hashes, provenance and probe results are in `durable_unit_results.json`.

The campaign used up to 8 concurrent workers. It started 25 worker calls. New R5.7 unit runtimes ranged from 111.996 to 177.561 seconds, with a mean of 151.453 seconds.

## Incomplete acceptance

- 51 of the 105 production statistical units have no durable result.
- Final aggregation was not produced.
- No scientific artifact seal was produced.

## Expenditure

| Item | Amount |
| --- | ---: |
| R5.7 reservation | $13.28611446 |
| Modal billed CPU | $0.52461821 |
| Modal billed memory | $0.34595996 |
| R5.7 settled expenditure | $0.87057817 |
| Unused reservation released | $12.41553629 |
| R5.5, R5.6 and R5.7 combined expenditure | $2.58446371 |
| Original cumulative ceiling | $15.00 |
| Project ledger consumed total after reconciliation | $32.31831526 |
| Project ledger reserved amount after reconciliation | $0.00 |
| Stage ledger committed total after reconciliation | $2.70344529 |

Both ledgers record R5.7 as settled at $0.87057817. The campaign state's expenditure estimate was $0.8569911832913256. Reconciliation uses the Modal billing report for the application, retrieved at 02:25:19 CST.

## Authorization

`RECOVERY_AUTHORIZED` and `RECOVERY_PAID_EXECUTION_AUTHORIZED` are disabled. `OWNER_LAUNCH_AUTHORIZATION_RECORDED` remains true as the historical record of the owner's authorization. A further invocation requires new authorization.

## Historical evidence

The archived R5.5 and R5.6 evidence remains unchanged. No GPU execution, routing re-extraction, T013 work, or sealed-test access occurred.
