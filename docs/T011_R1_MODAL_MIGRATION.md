# T011-R1 Modal CPU migration

**Status:** detached Modal CPU execution with durable Volume checkpoints.  
**Authorization:** `T011-R1-modal-cpu-corrected-analysis` under a `$30` incremental planning ceiling.  
**Original T011 archive:** `execution_records/t011/` is preserved unchanged.

## Detached execution

Paid analysis launches with `app.run(detach=True)` and `run_remaining_analysis.spawn(...)`. The ephemeral app survives laptop shutdown, network loss, and Cursor termination. Monitor with:

```bash
modal app logs <app_id>
modal volume ls routerinterp-t011-r1 checkpoints
```

## Durable storage

Modal Volume `routerinterp-t011-r1` (v2) mounts at `/vol/t011_r1`.

- Iteration checkpoints: `/vol/t011_r1/checkpoints/*/iteration_*.json`
- Permutation checkpoints: `/vol/t011_r1/checkpoints/*/iteration_*/permutations/`
- Final artifacts: `/vol/t011_r1/artifacts/`
- Controls / spend estimates: `/vol/t011_r1/controls/`
- Stop flag: `/vol/t011_r1/STOP_AT_CHECKPOINT`

Volume commits run after checkpoint writes. Seed the Volume from verified local recoveries before cutover.

## Resume rules

Complete `iteration_*.json` files are skipped. Incomplete iterations resume from verified permutation checkpoints. Statistical methodology, nested folds, and 200 permutations are unchanged.

## Safeguards

Cloud-side checks enforce the planning ceiling (including prior spend), coordinator timeout, and stop-flag termination at iteration boundaries.

## Out of scope

No sealed-test access. No threshold changes. No T012. No causal interventions.
