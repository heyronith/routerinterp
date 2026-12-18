# T011-R2-A-R4 — Real experiment execution integration

**Baseline:** `5e5fa4b8b5873ef023ce2e712fcab943bae17cd2`  
**Budget:** `$0` (no GPU). Owner-authorized cumulative ceiling **`$15`**.

## Audit response

The independent audit rejected R3’s `declare_execution_ready: true`. This gate
withdraws that declaration and integrates the actual production workflow under
mocks of **external Modal/volume dependencies only**.

## Integrated workflow

1. **Launch** — real preflight + fail-closed launcher (refuses without GPU auth).
2. **Monitor** — `monitor_until_termination` polls session function calls via
   T010 `poll_function_call`, with `AggregateWatchdog` + `ExpenditureWatchdog`
   active through verified app stop.
3. **Retrieve** — `retrieve_activations_from_volume` uses T010
   `_modal_volume_get_directory` and `verify_checkpoint_integrity`.
4. **Analyze** — `analyze_retrieved_activations` / `cmd_analyze` require
   retrieved activations; `allow_synthetic` is hard-refused.
5. **Closeout** — records status, spend, provenance, and scientific outputs.

## Corrections

- Worker environment propagation (`worker_environment`, Modal function `env`,
  auth token env mirror).
- Checkpoint integrity verification against on-disk `.npy` hashes.
- Model artifact path resolution via T010 `DEFAULT_ARTIFACT_SUBDIR` layout.
- Observed runtime verification from worker `load_meta` (not launcher-only).
- Watchdogs remain active for the full remote monitor lifecycle.

## Explicit non-goals

- No GPU launch; `GPU_EXECUTION_AUTHORIZED=False`.
- No sealed-test access, permutation reruns, or T012.
- Frozen 120-record sample and T011-R1 thresholds unchanged.

## Disclosures

See `execution_records/t011_r2/execution_integration/remaining_placeholders.json`.

## Evidence

`execution_records/t011_r2/execution_integration/`

**declare_workflow_integrated:** true  
**declare_execution_ready:** false (until post-audit GPU approval)

Stop for independent audit before launching the GPU experiment.
