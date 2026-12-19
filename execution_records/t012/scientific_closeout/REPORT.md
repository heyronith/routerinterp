# T012 — Final Scientific Closeout

- Baseline: `3b2bc5a078f702e5c6617fc714bd9643dec4d4c6`
- Closeout git: `3b2bc5a078f702e5c6617fc714bd9643dec4d4c6` (tree=clean)
- Research-lead verdict: **QUALIFIED_COMPLETE**
- Budget for this closeout: **$0**
- Further T012 computation: **not authorized**
- T013: **not started** · IPR-03: **ready for external review** (not started)

## Research-lead decisions

| Finding | Decision |
|---------|----------|
| Technical router visibility | **PASS** |
| Adjusted observational association | **inconclusive** |
| Discriminant-pattern distinctness | **failed** |
| Calibration | **incomplete** (computational timeout) |
| Causal / affect-specific claims | **not claimed** |

## Expenditure reconciliation

| Component | Measured USD |
|-----------|-------------:|
| T012-B attributable (corrected) | 0.138474 |
| T012-D-R2 Modal calibration (timeout) | 1.051341 |
| T012-D corrected analysis | 0.000000 |
| **T012 attributable total** | **1.189815** |

Reservation `T012-D-synthetic-calibration` released; measured `1.051341` recorded as consumed.
Outstanding T012 reservations remaining: `[]`.
Details: `expenditure_reconciliation.json`.

## Monitor failure

Documented in `MONITOR_FAILURE.md` / `monitor_failure.json`. Local monitor did not
write artifacts on `FunctionTimeoutError`; failure archived post-hoc. No retry.

## Historical evidence preserved

All prior T012 trees remain in place (see `historical_evidence_index.json`), including
`t012_d/r2_closeout/` and production routing artifacts. Not rewritten.

## Claim boundaries

See `CLAIM_BOUNDARIES.md` / `claim_boundaries.json`. Exploratory amendment
`T012-D-STAT-01` remains frozen; exploratory-only.

## Stop

Qualified T012 completion archived. Schedule **IPR-03** under research-lead
authority. Do **not** begin T013 or authorize further T012 compute from this task.
