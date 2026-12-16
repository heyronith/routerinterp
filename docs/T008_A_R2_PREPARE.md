# T008-A-R2 — Final Launch Readiness

**Baseline:** `ad0d8b3844d2acf3f0df1d4d30784bbf2017db3d`  
**Authorization:** `$0` local preparation. No paid execution.

## Corrections

1. **Five routing-stability repeats** — each of the 32 prompts executes all five preregistered B=1 repeats.
2. **Observed numerical floor** — matched floor comparisons use observed repeated-forward disagreement counts and denominators. Synthetic zero floors are not substituted. The exact-zero identity gate is preserved.
3. **Catalog pin** — remote/live catalogs are verified against the committed catalog SHA-256 before scoring.
4. **Termination + independent watchdog** — finalize always verifies Modal termination, including terminal poll exceptions. Detached launch starts an independent monitor/watchdog that is not tied to the launcher process.
5. **Suite sample sizes** — preregistration and campaign plan document identity (`n=32`), positive-control (`n=1`, first seq-bin 128 prompt), prefix-cache (`n=4`, first prompt per length bin; 24 comparisons), and throughput (`n=1`) subsets.
6. **Workload recalculation** — forward counts and billable seconds recomputed for five repeats and the documented suite; proposed ceiling remains **$8**.

## Preserved

- Historical `execution_records/t008_a/` and `execution_records/t008_a_r1/`.
- Positive control: expert **0**, bias **+5**, id `T008-eng-router-logit-bias-v1`.
- No retired 2× reinstatement; no universal 6% floor.

## Non-goals

Paid execution; threshold relaxation; scientific dataset access; T009.
