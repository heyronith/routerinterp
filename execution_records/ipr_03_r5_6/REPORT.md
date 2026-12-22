# IPR-03-R5.6 — Parallel Production Recovery

Status: failed because of an unexpected orchestrator failure. The scientific workload is incomplete. IPR-03 remains uncleared. This evidence is submitted for principal-scientist audit.

## Execution identity

| Item | Value |
| --- | --- |
| Campaign | `IPR-03-R5_6-production` |
| Invocation | `IPR-03-R5_6-production-1` |
| Execution SHA | `a9e74480180572a8d66b997b278229b6a5bbe069` |
| CI at execution SHA | [run 50975801089](https://github.com/heyronith/routerinterp/actions/runs/50975801089), success |
| Modal application | `ap-AncB2g4NKZE3momCf8st50` |
| Orchestrator function call | `fc-01MAE6APHPT8HVG5TQD5FF323B` |
| Application created | 2026-12-22 00:16:53 CST |
| Application stopped | 2026-12-22 00:48:43 CST |
| CI-01 integration commit | `23c9d14720e23f52e41c5f420fe2d2e5772f47ed` |
| CI-01 full validation at integration commit | [run 50988848557](https://github.com/heyronith/routerinterp/actions/runs/50988848557), success |

The execution SHA is recorded separately in `execution_identity.json`. The CI-01 integration changed CI configuration and CI evidence. It did not change `src`, `modal_jobs`, or `tests` relative to the execution SHA. Later evidence commits are separate from the execution SHA.

Execution ran from the clean isolated worktree `/tmp/routerinterp-r56-execution` at the execution SHA. The uncommitted modifications in the main checkout were left in place.

## Failure

At 00:48:08 CST, the initial orchestrator function call had status `failed`:

```text
PreflightError: campaign state already exists; recover without launching duplicate workers
```

The application logs contain three occurrences of:

```text
Container terminated due to preemption. Your Function will be restarted with the same input.
```

The subsequent traceback ends at the generation-0 duplicate-state check in `/root/ipr03_r5_6_campaign.py`, line 182. Modal restarted the generation-0 orchestrator with the same input after preemption. That restarted invocation found the existing campaign state and refused to continue.

The campaign state remained `running`, with phase `parallel` and no recorded stop reason. Its last update was 00:44:33 CST. It listed one orchestrator, generation 0, and no successor calls.

No retry or successor was launched. Finalization recorded `launched_workers: false` and `automatic_retry: false`.

## Termination

Finalization stopped application `ap-AncB2g4NKZE3momCf8st50` and verified its state as `STOPPED` at 2026-12-22 06:48:43 UTC. The application list after stopping reports `stopped`, with 0 tasks. The active container list is empty.

## Durable results

Retrieval copied 217 remote files. Retrieval integrity verification succeeded.

| Result | Count |
| --- | ---: |
| Required production statistical units | 105 |
| Production statistical units with durable results, including the accepted R5.4 unit | 29 |
| Newly computed production units with durable results | 28 |
| Accepted R5.4 unit preserved | 1 |
| R5.4 logistic-probe supplement with durable result | 1 |
| Production statistical units without durable results | 76 |

The final campaign state recorded 21 completed results, including the supplement, and listed 8 assignments as active. Those 8 assignments had durable `result.json`, `completion.json`, and `runtime.json` files. They are preserved and included in the durable-result counts above. Their completion records match the SHA-256 hashes of their result files.

All 28 new production-unit results and the supplement passed the genuine residualized logistic-probe validation. Per-unit AUROC values, bootstrap intervals, result hashes, and runtimes are in `durable_unit_results.json`.

The accepted R5.4 result `fear_versus_other_affect__iter_0` retains SHA-256 `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a`. Its completion record states `imported_without_recomputation: true`. Its binding SHA-256 is `c1b8d49925077d322a493011fd3ec882942ceae8946135c956278722ecf580f0`. The supplement records `accepted_statistics_recomputed: false`.

There are 29 unique worker assignments for 29 distinct unit IDs.

## Concurrency and runtime

The pilot contained the supplement and `fear_versus_other_affect__iter_1`. Pilot validation occurred at 00:29:17 CST. The campaign then entered the parallel phase.

The campaign state records maximum active workers of 8. Runtime intervals of durable worker results overlap by at most 8.

The supplement took 52.858 seconds. The pilot production unit took 709.629 seconds. Newly computed production-unit runtimes ranged from 131.209 to 938.433 seconds, with a mean of 301.009 seconds.

## Incomplete acceptance

- 76 of the 105 production statistical units have no durable result.
- Final aggregation was not produced.
- No scientific artifact seal was produced.
- The campaign did not reach a successful terminal state.

## Expenditure

| Item | Amount |
| --- | ---: |
| R5.6 reservation | $14.99957818 |
| Modal billed CPU | $1.02644280 |
| Modal billed memory | $0.68702092 |
| R5.6 settled expenditure | $1.71346372 |
| Unused reservation released | $13.28611446 |
| Failed R5.5 expenditure | $0.00042182 |
| R5.5 and R5.6 combined expenditure | $1.71388554 |
| Original cumulative ceiling | $15.00 |
| Project ledger consumed total after reconciliation | $31.44773709 |
| Project ledger reserved amount after reconciliation | $0.00 |
| Stage ledger committed total after reconciliation | $1.83286712 |

Both ledgers record the R5.6 invocation as settled at $1.71346372. The final campaign state's own expenditure estimate was $2.334623761425686. Reconciliation uses the Modal billing report for the application.

The billing report was retrieved at 00:49:32 CST. Ledger snapshots and reconciliation are under `execution_records/ipr_03_r5_6/ledger/`.

## Authorization

`PARALLEL_CAMPAIGN_AUTHORIZED` and `PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED` are disabled. `OWNER_LAUNCH_AUTHORIZATION_RECORDED` remains true as the historical record of the owner's authorization. A further invocation requires new authorization.

## Historical evidence

The archived R5.5 evidence remains unchanged. No GPU execution, routing re-extraction, T013 work, or sealed-test access occurred.
