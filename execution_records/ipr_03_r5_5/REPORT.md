# IPR-03-R5.5 — Parallel CPU Production Campaign

Status: incomplete. The detached campaign failed during container startup before any statistical unit was computed. The failed computation was not retried. IPR-03 is not cleared. This report is submitted for principal-scientist audit.

## Commits and CI

| Item | Value |
| --- | --- |
| Baseline | `b5b8cf4c830d11b8c1efbad55798966ae634e8ce` |
| Execution commit | `5cbcea9b81eec824cb3bc7b5dc34298cbe62f6b5` |
| Execution CI | https://github.com/heyronith/routerinterp/actions/runs/50913246948, success at `5cbcea9b81eec824cb3bc7b5dc34298cbe62f6b5` |
| Evidence commit | The commit that adds this report. Its SHA and CI result are recorded in the final response because a commit cannot contain its own SHA. |

## Modal execution

| Item | Value |
| --- | --- |
| Application | `ap-xdFaYrErPcIcuI0mUzFxYu`, `routerinterp-ipr03-r5-5-parallel-cpu-production` |
| Orchestrator function call | `fc-01MADDCTP3TBZ8513HKPRHVAH1` |
| Input | `in-01MADDCTPE91VT3YVCR8ZN7FH9`, final status `TERMINATED` |
| Worker function calls | None. No worker was spawned. |
| Application created | 2026-12-21 17:01:08 CST |
| Application stopped | 2026-12-21 17:04:31 CST |
| Termination | Verified: `state: STOPPED`, `verified: true`, app ID matched |
| Active containers after stop | None |

The application was launched in detached mode after CI succeeded at the execution commit. The remote container imported `/root/ipr03_r5_5_campaign.py`. During module import, `build_image()` checked local image inputs relative to the module directory. On the remote container that directory is `/`, so the check looked for `/src` and raised:

```text
routerinterp.execution.budget_types.PreflightError: campaign image input missing locally: /src
Function fu-CJzRTfhrngRbTuLEisOsBe failed during startup.
```

The log records this startup failure 7 times. The orchestrator call ended with `RemoteError`. The remote output directory `ipr03_r5_5` was never created. The application was stopped after the failure was observed.

After the failure, image construction was changed so that a remote import returns the base image without checking local source paths. A test imports the module from a simulated remote layout with `modal.is_local()` false and confirms that the worker and orchestrator functions are defined. This correction has not been executed on Modal.

## Concurrency and runtime

- Configured concurrency: 8 worker containers, each with 8 CPU cores and 32 GiB.
- Actual concurrency achieved: 0 worker containers.
- Statistical computation runtime: 0 seconds.
- Application lifetime from creation to verified stop: 203 seconds, spent in failed startup attempts and shutdown.
- Sequential projection from the R5.4 unit duration of 650.074679234 seconds: 105 units require 68,257.84 seconds, and the remaining 104 units require 67,607.77 seconds, about 18.78 hours.
- Parallel speedup relative to the sequential projection: unavailable, because no production computation ran.

## Statistical units

| Item | Count |
| --- | --- |
| Required statistical units | 105 |
| Completed and accepted before R5.5 | 1, `fear_versus_other_affect__iter_0` from R5.4 |
| Statistical units computed by R5.5 | 0 |
| Outstanding statistical units | 104 |
| Outstanding R5.4 genuine-probe supplement | 1 |
| Genuine residualized logistic-probe results produced | 0 of 105 |
| Duplicate units | 0 |

The accepted R5.4 checkpoint remains unchanged. Its local archived copy and the remote volume copy both have SHA-256 `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a` after the failed campaign.

## Scientific implementation and limitations

The implementation adds `nested_tfidf_pc_activation_residualized_logistic_probe`. It fits L2 logistic regression on activation features residualized against TF-IDF principal components. Nuisance fitting, standardization and inner-fold C selection are local to training rows of the outer and inner topic-grouped folds. Lightweight tests check fold-local nuisance fitting, topic separation, the logistic estimator, and rejection of residualized direction projections as genuine probe results.

A lightweight equivalence test compared sequential `run_single_contrast` with the parallel unit computation on synthetic inputs with 2,000 bootstrap replicates and 200 permutations. The previously computed statistics matched.

No production scientific result was produced by R5.5. The genuine residualized logistic probe remains unavailable for all 105 units. Final aggregation did not run.

## Expenditure

| Item | Amount |
| --- | --- |
| Authorized campaign ceiling | $15 |
| Reservation in each ledger | $15.0 |
| Billed CPU | $0.00031520 |
| Billed memory | $0.00010662 |
| Settled campaign expenditure | $0.00042182 |
| Unused reservation released | $14.99957818 |
| Stage ledger committed total | $0.11940340 |
| Project ledger consumed total | $29.73427337, previously $29.73385155 |
| Outstanding reservations | $0 |

The stage ledger and project ledger record the same settled amount for `IPR-03-R5_5-production-1`. Billing came from `modal billing report --for today --resolution h --show-resources --json`.

`PARALLEL_CAMPAIGN_AUTHORIZED` and `PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED` are disabled. General paid authorization, CPU analysis authorization, GPU engineering authorization, hardware benchmark authorization and the R5.4 first-chunk authorization remain disabled.

## Acceptance criteria

| Criterion | Status |
| --- | --- |
| All 105 required statistical units accounted for | 1 completed previously, 104 outstanding |
| Genuine residualized logistic-probe results for every required unit | Not met, 0 of 105 |
| Accepted R5.4 results unchanged | Met |
| No duplicate or missing statistical units | No duplicates; 104 units missing |
| Scientific artifacts pass integrity verification | No R5.5 scientific artifacts were produced |
| Final aggregation passes | Not run |
| Modal applications verified terminated | Met |
| Expenditure reconciled across both ledgers | Met |
| Outstanding reservations equal zero | Met |
| Paid authorization disabled | Met |
| Implementation, documentation, tests and execution evidence committed and pushed | Met by the evidence commit |
| GitHub CI passes at the final evidence SHA | Reported with the evidence commit |

## Tests

- Before launch: R5.5 tests 26 passed; full suite 1,141 passed and 3 skipped.
- After the failure and correction: R5.5 tests 28 passed; full suite 1,144 passed and 3 skipped.
- `ruff check .` passed.
- The full suite rewrites historical T005-S2-B-R2 and T012 evidence during execution. Those files were restored to their committed contents.
- `tests/test_ipr03_r5_1_corrections.py::test_paid_authorization_and_ledger_unchanged` now includes the R5.5 campaign cost, bounded by $15, in its expected project-ledger total.

## Evidence paths

- `execution_records/ipr_03_r5_5/prelaunch/`
- `execution_records/ipr_03_r5_5/lifecycle/IPR-03-R5_5-production/IPR-03-R5_5-production-1/`
- `execution_records/ipr_03_r5_5/ledger/`
- `execution_records/ipr_03_r5_5/post_failure_r5_5_tests.txt`
- `execution_records/ipr_03_r5_5/post_failure_full_suite.txt`
- `execution_records/ipr_03_r5_1/stage_budgets/cpu_statistical_analysis.json`

## Unresolved findings

1. The campaign failed during remote container startup because image construction checked local paths during remote module import. The correction is implemented and tested locally, and it has not run on Modal.
2. The remaining 104 statistical units and the genuine residualized logistic-probe supplement for the R5.4 unit are outstanding.
3. No genuine residualized logistic-probe result exists for any required unit.
4. Final aggregation has not run.
5. Parallel concurrency, production runtime and speedup could not be measured.
6. A further invocation requires principal-scientist review and authorization. The failed invocation was not retried.

No routing re-extraction, GPU engineering validation, T013 execution or sealed-test access occurred. IPR-03 remains uncleared.
