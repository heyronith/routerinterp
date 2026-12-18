# T011-R2-A — Reproducibility protocol finalization

**Baseline:** `8cbe8dbea10f69aa093a9f57ffa0d16229c20f58`
**Protocol bind:** `daf604a21df0f0b9923c3b2673be7e8b9c831334` (clean)

Budget `$0`. Local protocol finalization only. No remote execution, GPU allocation, permutation reruns, sealed-test access, or T012.

## Corrections vs T011-R2 planning snapshot

- Session-probe gate: upper 95% CI ≤ `0.60` (not lower bound).
- Insufficient precision → `inconclusive` (not pass).
- Topic-grouped CV and bootstrap; paired records stay together.
- Pairwise compares: historical↔A, historical↔B, A↔B.
- Historical discrepancies reported by original session + category.
- Identical-sample directions are the acceptance target; full-discovery frozen EOC directions are reporting-only.
- Aggregation and acceptance rules prespecified across categories and iterations.

## Retained

- Pilot sample: `120` records (unchanged under `sample_pilot.json`).
- Pilot planning ceiling: `$1.69` (not authorized for spend).
- Prior T011 / T011-R1 / T011-R2 planning scientific evidence.

## Local pipeline

- Dry-run preflight (clean SHA required for future GPU exec).
- Pinned checkpoint / tokenizer / precision / policy / hardware.
- Independent process + model initialization plans for A/B.
- Synthetic regression analysis (no GPU).
- Budget safeguard refuses paid execution under `$0`.

Stop for independent audit. Do not start GPU execution or T012.
