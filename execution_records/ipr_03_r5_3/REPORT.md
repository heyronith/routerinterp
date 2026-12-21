# IPR-03-R5.3 — Runtime Compatibility and Integrated Runtime Measurement

Baseline: `9c1798204742b8756dd477a46362333c0f6c718d`.

Preparation expenditure: $0. No paid execution was started. Paid execution, CPU analysis, GPU engineering and standalone calibration authorization flags remain disabled.

## Runtime compatibility

- `load_committed_discovery_evidence` uses the pinned committed-evidence manifest and file hashes. It does not invoke Git.
- The manifest loader rejects missing and duplicate record IDs and retains partition and pool fields.
- A null `expected_category_count` in the production manifest is ignored. A non-null override that differs from the frozen category count is still refused.
- `execution_records/ipr_03_r5_3/acceptance/packaged_runtime_loaders.json` records successful input loading in a packaged layout with no Git executable and no Git checkout. It covers 840 discovery records and the input-loading paths for CPU analysis, the cancelled calibration loader, natural contrasts, the routing audit, GPU engineering authentication and preflight, and re-extraction target loading. Re-extraction was not executed.

## Failure artifacts and recovery

- Stage workers seal failure artifacts if execution raises. Sealing errors do not replace the original exception.
- Recovery reads persisted application and function-call identities, stops the application, captures billing and retrieves artifacts. Recovery does not launch another invocation.
- Interrupted recovery attempts remain recorded.
- Stage-ledger settlement recomputes committed expenditure from settled amounts and outstanding reservations.

## Routing integrity

- The standalone IPR-03-R5.2 Modal routing audit remains recorded as failed in `execution_records/ipr_03_r5_2/REPORT.md`.
- The GPU engineering worker runs `routing_integrity_preflight` before model loading.
- The preflight requires 120 verified traces, agreement with the frozen retrospective hashes, and agreement with the frozen expert-selection record, including selected expert 4.
- Fixture-loader privileges supplied in a production payload are refused before the routing preflight.
- `execution_records/ipr_03_r5_3/acceptance/routing_integrity_preflight_local.json` records the local preflight result: 120 traces verified and expert 4 matched.

## Standalone calibration cancelled

The standalone CPU production-statistics calibration stage is cancelled. Its launcher, worker and calibration function refuse execution. `execution_records/ipr_03_r5_3/calibration_readiness.json` retains the earlier preparation and marks its launch commands as cancelled.

## Runtime measurement in the first production-analysis chunk

- The first production-analysis chunk is `chunk_0000` of `cpu_statistical_analysis`. It executes one production unit at 2,000 bootstrap replicates and 200 permutations.
- After that unit completes, the worker writes `production_runtime_measurement.json` with the unit identity, duration and statistical settings.
- The measurement is bound to the production input binding. A measurement from another workload or from different statistical settings is refused.
- Later invocations in the same campaign require that measurement and use an assigned bounded chunk. The later plan retains `chunk_0000` for the first unit and divides the remaining units according to the measured duration.
- Production units run sequentially. Each completed unit is hash-bound, and on the Modal volume it is committed before the next unit starts.
- Bound completed units are included in aggregation even if their chunk stopped before its chunk checkpoint was written.
- An authorized resume can bind a completed unit checkpoint that was written before its binding was recorded.
- Incomplete workloads do not export directions or lock artifacts.

## Timeout safeguards and expenditure monitoring

- The production CPU worker timeout is limited to 7,200 seconds.
- The chunk limit is 3,600 seconds, half of the worker timeout.
- Before starting another unit, the worker checks whether elapsed time plus the measured unit duration would exceed the chunk limit. If it would, the worker stops and preserves completed units.
- If the measured unit exceeds the chunk limit, later chunks are refused and the completed first-chunk computation remains preserved.
- The existing lifecycle monitors execution, stops and verifies the application, captures billing and retrieves artifacts.
- The CPU production stage ceiling remains $25.00. The timeout cost of one 7,200-second invocation is $1.266048 at $0.633024 per hour, with 8 CPU cores and 32 GiB.
- Details: `execution_records/ipr_03_r5_3/integrated_runtime_measurement.json`.

## Tests

`execution_records/ipr_03_r5_3/acceptance/pytest_full.xml`: 1,111 tests, 0 failures, 0 errors, 3 skipped.

Earlier full-suite failures are retained as `pytest_full_fixture_refusal_order_failure.*` and `pytest_full_lock_pin_order_failure.*`.

The integrated measurement tests replace statistical unit execution with checkpoint-writing substitutes. They verify control flow, checkpoint preservation, statistical settings and chunk planning. They are not runtime measurements of production computation.

## Limitations

- The duration of a production unit at 2,000 bootstrap replicates and 200 permutations has not been measured. The first authorized production-analysis chunk is intended to measure it.
- The first unit's duration is unknown before it runs. The 7,200-second worker timeout remains the hard limit. If that unit does not finish before the timeout, it has no completed checkpoint and would be repeated by an authorized resume.
- If a first-chunk unit checkpoint is completed but its timing record is lost before `production_runtime_measurement.json` is written, an authorized resume reuses the checkpoint without a duration and does not create a measurement.
- Sequential production execution preserves each completed unit individually. It does not use process-level parallelism across units.

## Expenditure

Project ledger consumed total: $29.61486997. Reservations: none. IPR-03-R5.3 preparation expenditure: $0.

## Stop

Stop for principal-scientist audit. Paid execution requires principal-scientist audit and owner authorization. No re-extraction, GPU engineering execution, CPU production execution, T013 or sealed-test access occurred.
