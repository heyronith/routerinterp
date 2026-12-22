# IPR-03-R5.6 pre-launch preparation

Baseline: `8c87e72a349c58b8ba5851dc70eb6c00a931ea63`.

Status: implementation and pre-launch checks are prepared. Paid execution has not started. The task requires explicit owner authorization before launch, and that authorization has not been recorded. `PARALLEL_CAMPAIGN_AUTHORIZED`, `PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED` and `OWNER_LAUNCH_AUTHORIZATION_RECORDED` are false.

## Identity and budget

| Item | Value |
| --- | --- |
| Campaign | `IPR-03-R5_6-production` |
| New invocation | `IPR-03-R5_6-production-1` |
| Preserved failed invocation | `IPR-03-R5_5-production-1`, application `ap-xdFaYrErPcIcuI0mUzFxYu` |
| Remote output | `ipr03_r5_6/cpu_statistical_analysis/IPR-03-R5_6-production` |
| Original cumulative ceiling | $15 |
| Failed R5.5 charge | $0.00042182 |
| Proposed remaining ceiling | $14.99957818 |

The R5.5 evidence files are unchanged. Their SHA-256 hashes are recorded in `r5_5_evidence_sha256.txt`.

## Pre-launch corrections

1. Local image construction is in `modal_jobs/ipr03_r5_6_image.py`. The runtime module `modal_jobs/ipr03_r5_6_campaign.py` imports that builder only when `modal.is_local()` is true. A remote import defines the base image without reading local files. A test copies the packaged inputs into the remote filesystem layout, places the runtime module at `root/ipr03_r5_6_campaign.py`, and imports it in an isolated subprocess with remote initialization enabled and no Git on `PATH`. The subprocess also loads authenticated discovery inputs, verifies the methodology lock, and imports NumPy and Torch.
2. The orchestrator and worker functions check campaign authorization and the lifecycle authorization. Local calls to both functions are refused while authorization is disabled. With authorization enabled in the test, lifecycle authorization succeeds and an unassigned worker request is refused. Authenticated discovery loading reproduces the accepted R5.4 binding `c1b8d49925077d322a493011fd3ec882942ceae8946135c956278722ecf580f0`, and the methodology lock matches its committed pin.
3. Recovery detects an orchestrator failure when campaign state was never created, and it detects failure of a successor orchestrator. Finalization stops the application and records verified termination in those cases. The application identity is read from `app_identity.json` when the launch identity is unavailable.
4. Cumulative cost estimation includes finished and active workers from assignment time, the active final-aggregation call, startup and shutdown allowances for each worker call, every orchestrator generation including overlap during handoff, and orchestrator shutdown allowances. The ceiling enforced is $14.99957818.
5. Scientific outputs are stored under `scientific/`, and the artifact seal covers that directory. Campaign state, state history, assignments, failures, invocation records and R5.4 compatibility records are stored under `lifecycle/`. A test confirms that later lifecycle updates leave the scientific seal valid.
6. Aggregation accepts a genuine residualized logistic probe only when it reports success, has finite AUROC, has a finite ordered bootstrap interval within [0, 1], uses 2,000 bootstrap replicates, has finite out-of-fold scores matching their hash, covers all five outer folds and every held-out row, records inner folds with fold-local nuisance fitting, and records selected regularization values for every outer fold. Invalid results are listed with reasons.
7. The recovery uses invocation `IPR-03-R5_6-production-1`. Launch checks that the failed R5.5 termination record exists and checks for running applications, running containers and an existing R5.6 remote output. The current check found no running applications, no running containers and no R5.6 remote output.

## Execution plan

The pilot runs the R5.4 genuine logistic-probe supplement and one full production statistical unit, with concurrency limited to two. After both results are durable, hash-bound and valid, concurrency increases to eight. Each worker has 8 CPU cores, 32 GiB memory and a 7,200-second timeout. Automatic retries are zero.

The accepted R5.4 checkpoint on the remote volume still has SHA-256 `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a`.

## Tests

- Campaign tests in `tests/test_ipr03_r5_5_parallel_campaign.py` and `tests/test_ipr03_r5_6_recovery.py`: 54 passed.
- Full suite: 1,170 passed, 3 skipped.
- `ruff check .`: passed.

## CI

GitHub CI for preparation commit `0b034538d11b349aad2424d1c312d24585cb2745` failed: https://github.com/heyronith/routerinterp/actions/runs/50961843686. The failing test, `test_duplicate_running_worker_check_reports_current_state`, called `modal app list`, and the CI runner has no Modal token: `Error: Token missing. Could not authenticate client.` The test now supplies controlled Modal CLI responses and checks that running applications, running containers and an existing remote output each block launch. The live duplicate-worker check is recorded separately in `duplicate_worker_check.json`.

## Launch

Launch remains blocked until explicit owner authorization is recorded. No Modal application was launched for R5.6.
