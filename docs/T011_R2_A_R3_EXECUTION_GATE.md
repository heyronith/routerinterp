# T011-R2-A-R3 — Integrated execution gate

**Baseline:** `45bcbc663a266e132339e6034c4b492382e032c2`  
**Budget:** `$0` (no GPU). Owner-amended cumulative ceiling **`$15`**.

## Resolved blockers

1. **CI fixture** — committed `tests/fixtures/t011_r2_pilot_discovery_rows.json`; pilot join no longer requires gitignored development JSONL.
2. **Ceiling** — `$3.4456` L40S×2 envelope reconciled under `$15`; historical `$1.69` preserved as evidence only.
3. **Observed runtime** — `verify_observed_runtime_properties` checks worker load_meta, not only launcher expectations.
4. **Controls** — `ExpenditureWatchdog`, `AggregateWatchdog`, `CancelToken`, `IncrementalVolumePersistence` wired into launch/runtime/mocks.
5. **Checkpoints** — bound to run id, activation hashes, record IDs, text hashes, execution SHA.
6. **Command** — `python -m routerinterp.representations.t011_r2.command {preflight,launch,monitor,retrieve,analyze,closeout}`.
7. **Auth propagation** — payload tokens + remote `verify_worker_authorization`.
8. **Controls exercised** — mocked Modal positive, interrupt, and fail-spawn paths.

## Explicit non-goals

- No GPU launch; `GPU_EXECUTION_AUTHORIZED=False`.
- No sealed-test access, permutation reruns, or T012.
- Frozen 120-record sample and T011-R1 thresholds unchanged.

## Evidence

`execution_records/t011_r2/execution_gate/`

Stop for independent audit before launching the GPU experiment.
