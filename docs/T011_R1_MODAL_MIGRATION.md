# T011-R1 Modal CPU migration

**Status:** paid Modal CPU execution authorized under a `$30` incremental planning ceiling.  
**Baseline correction:** T011-R1 statistical validity controls remain frozen.  
**Original T011 archive:** `execution_records/t011/` is preserved unchanged.

This note records the Modal CPU migration procedure. It does not change constructs, the 200-permutation schedule, nested folds, hyperparameter selection, `alpha = 0.05`, or chance AUROC `0.5`. Sealed test data remain closed.

## Completed local work

The local T011-R1 process continues until a later checkpoint-boundary stop is explicitly confirmed. Completed iteration checkpoints are verified and copied before any stop.

## Checkpoint-boundary stop

A safe stop occurs only after a complete iteration checkpoint is on disk. In-flight permutation work is not a stop point.

Procedure:

1. Verify existing iteration checkpoints.
2. Leave the live process running during preparation.
3. Wait for the next complete `iteration_*.json`.
4. Stop the live process only with an explicit `--confirm-stop` after that boundary.
5. Resume from verified checkpoints. Resume still requires a verified git SHA. Source edits fail closed. Runtime files under `execution_records/t011_r1/` may be present.

## Modal CPU execution

Independent permutation replicates are the parallel unit. Contrast-iterations remain sequential at the coordinator so nested residualization, bootstrap, and shared outer folds stay intact.

Workers call the same `_permutation_job` kernel as local execution. Payloads are JSON-serialized arrays. Each completed replicate is written as a permutation checkpoint. Progress is recorded after every completed replicate.

Paid launch requires the registered run `T011-R1-modal-cpu-corrected-analysis` and `T011_R1_MODAL_PAID_EXECUTE=1`. Projected expenditure above `$30` is refused before launch.

## Resource planning

Configurations of 32, 64, and 128 aggregate CPU cores are evaluated from measured one-core permutation throughput. Modal CPU Functions support at most 64 cores per container, so aggregate parallelism uses 1-core workers. The selected configuration is the shortest projected wall clock; expected expenditure is nearly occupancy-invariant because billing follows requested CPU and memory.

## Out of scope

No sealed-test access. No threshold changes. No T012. No causal interventions.
