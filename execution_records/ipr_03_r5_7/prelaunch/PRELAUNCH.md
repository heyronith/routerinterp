# IPR-03-R5.7 — Preemption-Resilient Production Completion

Status: owner authorization for R5.7 execution with a maximum additional expenditure of $13.28611446 is recorded in `owner_authorization.json`. The owner reported that principal-scientist pre-launch review passed. Launch requires successful full validation at the authorized execution SHA.

## Identity

| Item | Value |
| --- | --- |
| Baseline | `24b10fd777599a95e8c803f9bf4dfa6606e14ed4` |
| Scientific campaign | `IPR-03-R5_6-production` |
| New invocation | `IPR-03-R5_7-production-1` |
| Remote output | `ipr03_r5_7/cpu_statistical_analysis/IPR-03-R5_6-production` |
| Preserved invocation | `IPR-03-R5_6-production-1` |
| Preserved execution SHA | `a9e74480180572a8d66b997b278229b6a5bbe069` |
| Modal application name | `routerinterp-ipr03-r5-7-preemption-resilient-production-completion` |

The new remote output is separate from the historical R5.6 output. Preserved result and completion files retain their original invocation IDs and execution SHAs.

## Preserved results

`preserved_r5_6_manifest.json` lists 119 preserved files and their SHA-256 hashes from the archived R5.6 evidence. Each source file matches the archived hash manifest.

The preserved set contains 29 statistical units, including the accepted R5.4 unit `fear_versus_other_affect__iter_0`, and the R5.4 logistic-probe supplement. Import copies these files byte-for-byte into the new output.

Before reuse, each preserved unit is checked against its archived file hashes, completion-record result hash, scientific binding, completion status, and genuine residualized logistic-probe requirements. The accepted R5.4 result is checked against `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a`. These checks are repeated whenever durable results are read during orchestration.

Outstanding work is reconstructed from verified durable results. The durable results leave 76 outstanding units. The stale R5.6 orchestration state listed 84 outstanding unit IDs because it still listed 8 assignments as active although their results were durable.

## Preemption and restart handling

- Only the orchestrator is configured with `nonpreemptible=True`. Workers use standard preemptible CPU containers.
- Modal SDK 1.7.0, the pinned version, accepts `nonpreemptible` and forwards it to scheduler placement. See `sdk_compatibility.json`.
- The orchestrator cost estimate applies a threefold multiplier to its CPU and memory price. Its hourly estimate is $0.189432.
- A generation-0 orchestrator that re-enters existing campaign state for the same invocation resumes that state and records the restart. It reconciles assignments and durable results before scheduling.
- Workers record a claim containing their function call ID when they start, before waiting for the assignment record.
- If an interruption occurs after worker creation and before the function call ID is persisted, reconciliation adopts the call ID from the worker claim.
- If a worker starts before its assignment is persisted, reconciliation reconstructs the assignment from the worker claim and does not schedule that unit again.
- The worker waits for its assignment to be persisted before computing.
- A worker that finds a verified completed result returns that result without recomputation.
- Multiple function calls claiming the same assignment stop the campaign as a duplicate assignment.
- Scientific computation failures are recorded separately from infrastructure interruptions. Neither is retried automatically.
- The campaign starts directly in the parallel phase with eight workers. The pilot is not repeated.

## Budget

| Item | Amount |
| --- | ---: |
| Original cumulative ceiling | $15.00 |
| R5.5 settled expenditure | $0.00042182 |
| R5.6 settled expenditure | $1.71346372 |
| Maximum additional R5.7 expenditure | $13.28611446 |

Projected R5.7 cost for 76 units and final aggregation, including the orchestrator multiplier:

| Unit-duration assumption | Projected cost |
| --- | ---: |
| Observed R5.6 mean, 301.009 seconds | $4.378721 |
| Accepted R5.4 duration, 650.075 seconds | $9.218074 |
| Observed R5.6 maximum, 938.433 seconds | $13.215795 |

## Tests

`recovery_tests.txt` records 23 passing R5.7 tests. They cover preserved-artifact verification, reconstruction of outstanding work, orchestrator restart, interruption between worker creation and assignment persistence, recognition of completed results, separation of infrastructure interruptions from scientific failures, nonpreemptible configuration, the price multiplier, remote import, and refusal of launch without owner authorization.

## Launch

Launch requires successful full validation at the exact authorized execution SHA and the other pre-launch checks. Owner authorization is recorded.
