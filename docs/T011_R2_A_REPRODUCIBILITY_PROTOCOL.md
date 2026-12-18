# T011-R2-A — Reproducibility protocol finalization

**Baseline:** `8cbe8dbea10f69aa093a9f57ffa0d16229c20f58`  
**Budget:** `$0` (local protocol finalization only)  
**Non-goals:** No remote execution, GPU allocation, permutation reruns,
sealed-test access, or T012.

## Retained from T011-R2 planning

- Pilot sample: **120 records** (15 topics × 4 categories × 2), seed
  `20261217`, under `execution_records/t011_r2/sample_pilot.json`.
- Pilot planning ceiling **`$1.69`** retained, not authorized for spend.
- Prior T011 / T011-R1 / T011-R2 planning scientific evidence unchanged.

## Scientific corrections (before any GPU execution)

1. **Session-probe gate:** pass requires upper 95% CI ≤ `0.60`
   (`balanced_session_probe_auroc_ci95_high_max`), not a lower-bound rule.
2. **Insufficient precision:** CI width above the decisive-call maximum, or
   too few topic clusters, yields **`inconclusive`**, never a pass.
3. **Topic grouping:** session-probe CV and bootstrap resample by topic;
   paired A/B rows for a topic stay together.
4. **Pairwise compares:** historical↔session-A, historical↔session-B,
   session-A↔session-B for activations and projections.
5. **Historical discrepancies:** reported separately by original extraction
   session and research category (reporting-only; not the primary gate).
6. **Direction modes:** identical-sample directions (same records and
   contrast definitions) are the acceptance target; full-discovery frozen
   T011-R1 EOC directions are reporting-only.
7. **Aggregation:** medians within category across iterations, then across
   categories; pass rules require overall median plus category/contrast
   quorum as frozen in `AGGREGATION_RULES`.

## Local pipeline

| Component | Role |
| --- | --- |
| `spec.py` | Frozen pins, acceptance, aggregation |
| `metrics.py` | Paired metrics; pass/fail/inconclusive |
| `analysis.py` | Pairwise activation/direction/projection + synthetic runner |
| `budget.py` | `$0` safeguard; refuses unpaid GPU spend |
| `preflight.py` | Dry-run: clean SHA, pins, lifecycle plans |
| `session_lifecycle.py` | Independent process + model init for A/B |
| `execute_protocol.py` | Archive under `execution_records/t011_r2/protocol/` |

Future GPU execution must bind a clean committed SHA and launch sessions A/B
in separate OS processes with cold model loads from the pinned checkpoint.

## Status

Protocol package archived under `execution_records/t011_r2/protocol/`.
Stop for independent audit. Do not start GPU execution or T012.
