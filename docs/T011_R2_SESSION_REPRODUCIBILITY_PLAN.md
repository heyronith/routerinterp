# T011-R2 — Session reproducibility and scientific feasibility plan

**Baseline:** `861361f580a73dcd783565791253840c09eb0713`  
**Budget:** `$0` (planning and local auditing only)  
**Non-goals:** No GPU execution, permutation reruns, sealed-test access, or T012.

## Scientific motivation

T011-R1 corrected nested statistics but left the extraction-session confound
intact: desperation/calmness are recovery-session collinear; relaxation is
resume-session collinear; frustration is nearly recovery-only. Causal work that
treats primary directions as construct-pure needs a paired reproducibility
check first.

## Minimal paired experiment

### Sample (pilot; recommended)

- **15 shared discovery topics** × **4 categories**
  (desperation, relaxation, calmness, frustration) × **2 records/topic**
- **120 unique records**, topic-balanced and category-balanced
- Deterministic selection seed `20261217`
- Manifest: `execution_records/t011_r2/sample_pilot.json`

Expanded (30 topics / 240 records) and full (60 topics / 480 records) tiers are
enumerated for cost planning only.

### Re-extraction protocol (proposed; not executed here)

1. Freeze the selected `record_id` list and text hashes.
2. Re-extract **identical texts** under two new controlled independent sessions:
   - `t011_r2_session_a_controlled`
   - `t011_r2_session_b_controlled`
3. Keep Path-C BF16 Huginn extraction policy identical to T010-B/R1.
4. Do **not** modify or replace existing T010/T011/T011-R1 evidence.
5. No automatic retries; no sealed-test access.

## Metrics

| Family | Metric |
| --- | --- |
| Activation | Paired cosine and L2 by iteration; median + topic-clustered bootstrap CI |
| Direction | Cosine between session-A and session-B directions; cosine to frozen T011-R1 end-of-core directions |
| Projection | Spearman/Pearson of paired projections onto frozen T011-R1 EOC directions; full-discovery vs OOF range stability |
| Session confound | Balanced session probe on the paired set; within-category session probe where dual-session exists |

## Acceptance criteria (frozen before execution)

These criteria govern T011-R2 reproducibility only. **T011-R1 feasibility
thresholds are not modified.**

> **Superseded for session-probe / precision / aggregation by T011-R2-A.**
> See `docs/T011_R2_A_REPRODUCIBILITY_PROTOCOL.md` and
> `execution_records/t011_r2/protocol/`. The planning snapshot below is
> retained as historical evidence; do not use the session-probe lower-bound
> rule for execution.

- Median paired activation cosine ≥ `0.95`; CI low ≥ `0.90`
- Direction cosine between independent sessions ≥ `0.90`
- Projection Spearman onto frozen T011-R1 EOC ≥ `0.90`
- Balanced session-probe 95% CI low ≤ `0.60` *(corrected in T011-R2-A to
  upper 95% CI ≤ `0.60`; insufficient precision → inconclusive)*
- Identical record IDs/texts; independent controlled sessions
- No sealed-test access; no automatic retries; no post-hoc threshold edits

## Lexical residualization cross-fold audit

- **T011-R1 primary path (`nested_crossfit_residualize`):** re-crossfits
  train-side scores within each outer-train split before OLS. Indirect
  cross-fold dependency in coefficient fit: **false**.
- **T011-R1 addendum residual path:** fits OLS on outer-OOF train scores.
  Indirect cross-fold dependency in coefficient fit: **true** (documented;
  not recomputed under this `$0` task). Future residual audits should mirror
  the primary nested re-crossfit pattern.

## Provenance / artifact-hash ordering correction

Hash manifests must be written **after** all other evidence files are final and
must exclude themselves. Shared helper:
`routerinterp.representations.t011_r2.provenance.write_artifact_hashes`.
T011-R1 addendum execution updated to finalize hashes last.

## Expenditure / runtime estimates (not authorized)

Anchored to T010-B-R1 measured platform billing
(`≈ $0.00120 / narrative`, `≈ 1.67 s / narrative`), with conservative
×5 + `$0.25` overhead for planning ceilings:

| Tier | Extractions (2 sessions) | Est. measured USD | Planning ceiling USD | Est. wall min |
| --- | ---: | ---: | ---: | ---: |
| Pilot (15 topics) | 240 | ≈ 0.29 | ≈ 1.69 | ≈ 6.7 |
| Expanded (30) | 480 | ≈ 0.58 | ≈ 3.13 | ≈ 13.3 |
| Full (60) | 960 | ≈ 1.15 | ≈ 6.00 | ≈ 26.7 |

This task spends `$0`. Future execution requires a separate authorization.

## Status

Planning package archived under `execution_records/t011_r2/`. Protocol
finalization: **T011-R2-A** (`execution_records/t011_r2/protocol/`). Stop for
independent audit. Do not start GPU execution or T012.
