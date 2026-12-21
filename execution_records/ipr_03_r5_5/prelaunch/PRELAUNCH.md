# IPR-03-R5.5 pre-launch verification

Baseline: `b5b8cf4c830d11b8c1efbad55798966ae634e8ce`.

The owner authorized an additional expenditure ceiling of $15 cumulatively across the parallel campaign. Paid execution is not started by this record. Launch requires successful GitHub CI at the execution commit.

## Configuration

| Item | Value |
| --- | --- |
| Platform | Modal, detached |
| Campaign | `IPR-03-R5_5-production` |
| Invocation | `IPR-03-R5_5-production-1` |
| Concurrent worker containers | 8 |
| CPU per worker | 8 cores |
| Memory per worker | 32 GiB |
| Worker timeout | 7,200 seconds |
| Orchestrator | 1 CPU, 2 GiB, 7,200-second timeout, successor handoff after 6,300 seconds |
| Automatic retries | 0 |
| Bootstrap replicates | 2,000 |
| Permutations | 200 |
| Remote output | `ipr03_r5_5/cpu_statistical_analysis/IPR-03-R5_5-production` |
| Campaign ceiling | $15 |

Worker price at the configured allocation: `(8 * 0.0000131 + 32 * 0.00000222) * 3600 = $0.633024` per container-hour. Eight workers cost $5.064192 per hour.

## Workload

The frozen workload contains 105 statistical units: 15 contrasts across iterations 0, 1, 2, 3, 4, 5 and 7. The accepted R5.4 unit `fear_versus_other_affect__iter_0` is imported byte for byte. The campaign schedules its genuine residualized logistic-probe supplement and the remaining 104 units, for 105 scheduled work items.

## Checks

- Resource availability: the Modal workspace `ronithworks` was reachable. `modal app list` showed the R5.4 application `ap-u6WJsYClEh75OoUhqcAPXy` stopped with 0 tasks, and no other application was running. The worker function is configured with `max_containers=8`.
- Authorization path: the launcher checks `require_parallel_campaign_authorized` and lifecycle kind `parallel_campaign`. The remote orchestrator and remote worker check the same authorization and lifecycle kind. Tests cover the authorized invocation, refusal of other invocations, disabled authorization, and refusal of changed statistical settings.
- R5.4 checkpoint compatibility: the remote volume `routerinterp-models` contains `ipr03_r5_1/cpu_statistical_analysis/IPR-03-R5_3-production/checkpoints/chunk_fear_versus_other_affect__iter_0.json`. Its downloaded SHA-256 is `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a`, equal to the accepted hash. The R5.4 campaign identity is compatible after excluding its execution SHA from the scientific comparison. The R5.5 output directory `ipr03_r5_5` did not exist before launch.
- Resume identity: the R5.5 scientific campaign identity excludes invocation execution SHAs. Invocation records store each execution SHA and orchestrator generation separately.
- Interruption recovery and concurrency safety: tests cover successor handoff with adoption of active calls, refusal of a stale orchestrator generation, completed units skipped on resume, duplicate assignment refusal, duplicate completion refusal, worker assignment checks, and checkpoint corruption stopping orchestration.
- Cumulative budget enforcement: tests cover the campaign ceiling, duplicate reservation refusal, stage ceiling enforcement, concurrency reduction when remaining budget is small, stopping before new assignments when the budget is exhausted, and cancellation of active workers at the budget threshold. The launcher reserves $15 in the stage ledger and the project ledger before creating the application.
- Packaged runtime without Git: production inputs loaded in a subprocess whose `PATH` contained no `git`, and the input binding equalled the accepted R5.4 binding `c1b8d49925077d322a493011fd3ec882942ceae8946135c956278722ecf580f0`.
- Unrelated stages: tests confirm that CPU statistical analysis through the R5.4 stage launcher, GPU engineering validation, routing-trace audit, standalone calibration, routing re-extraction, and hardware benchmarks remain refused while the parallel campaign is authorized.
- Equivalence: a lightweight integration test compares sequential `run_single_contrast` with the parallel unit computation on synthetic inputs using 2,000 bootstrap replicates and 200 permutations. All previously computed statistics match. The parallel unit additionally contains the genuine residualized logistic probe. Aggregation order is independent of completion order.

## Genuine residualized logistic probe

`nested_tfidf_pc_activation_residualized_logistic_probe` fits L2 logistic regression on activation features residualized against TF-IDF principal components. Outer folds and inner folds are topic grouped. Within each inner fold, TF-IDF principal components, the residualization regression and standardization are fit on inner training rows. Within each outer fold, the same nuisance fitting and standardization are fit on outer training rows. Logistic C is selected on the inner folds. Out-of-fold logistic scores provide the AUROC and topic-clustered bootstrap interval. Residualized direction projections remain recorded separately as `residualized_direction_score_proxy`.

## Local test results

- `tests/test_ipr03_r5_5_parallel_campaign.py`: 26 passed.
- Full suite: 1,141 passed, 3 skipped.
- `ruff check .`: passed.

The full suite rewrites historical T005-S2-B-R2 and T012 evidence files during execution. Those files were restored to their committed contents afterward.
