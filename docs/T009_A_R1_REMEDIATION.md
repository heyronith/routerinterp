# T009-A-R1 remediation report

**Baseline:** `483365ec0b1c0b7473ca284116dfac0ccc3bc0ca`  
**Budget:** `$0`  
**Evidence:** `execution_records/t009_a_r1/`  
**Original T009-A evidence preserved:** `execution_records/t009_a/`

This report records remediation of the research-lead findings F1–F6. It does not invent missing external-review prose.

## F1 — Human annotation

Implemented in `src/routerinterp/datasets/annotation.py`.

- Nominal Krippendorff α returns `null` when expected disagreement is zero.
- Scoring reports category-specific one-versus-rest α, category-specific exact agreement, per-rater source-label agreement, ambiguity rates, confusion matrices, partition counts, and Wilson 95% intervals.
- Invalid labels, unknown IDs, duplicate ratings, and incomplete submissions raise `RatingValidationError`.
- Annotation sample is stratified: 10 narratives per category per partition (210 total). Every category is represented in discovery, validation, and test.
- Acceptance checks compare observed α and primary source agreement against the approved provisional thresholds. Failures require research-lead review; thresholds are not lowered.
- Packet regeneration does not overwrite rating files that already contain labels.
- Regression tests cover degenerate agreement and incomplete ratings.

Human ratings remain uncollected. Paid annotation is unauthorized.

## F2 — Supplementary scenarios

Revised templates in `src/routerinterp/datasets/supplementary.py` and `execution_records/t009_a_r1/supplementary_templates.json`.

- Stimulus templates no longer name solvable, infeasible, or ambiguous classes and no longer instruct the expected answer.
- Feasibility is defined from objective constraint schemas.
- Response instructions are identical across factorial cells.
- Pressure is manipulated only through contextual consequences.
- Objective answer keys and scoring criteria are specified.
- The 16-family / 96-prompt design is preserved.
- Final prompts were **not** generated.

## F3 — Duplicate detection and dataset integrity

- MinHash/LSH screening remains in `QCEngine.apply_global_duplicates`.
- Exhaustive character 5-gram Jaccard was computed on all 1,520 selected primary and denoising narratives (1,154,440 pairs).
- Observed maximum Jaccard: `0.19077196095829635`. Pairs at or above 0.9: **0**. Clusters: **0**. No frozen-rule exclusions were required.
- Dataset hashes are unchanged from T009-A.
- Aggregate evidence is in `execution_records/t009_a_r1/dataset_integrity.json`. Test text is omitted.
- Test isolation is procedural loader policy, not cryptographic sealing.
- Default `load_development_records()` returns discovery rows only. Denoising loaders require `partition=discovery` and `pool=denoising_neutral`.

## F4 — P2-F3 correction

The reviewer-identified fields are `cpu_fixture_executed` and `pretrained_t008_validation_executed`.

Producing code now derives those flags from execution context:

- CPU fixture model + completed control → `cpu_fixture_executed=true`
- Non-fixture Path-C model + completed control → `pretrained_t008_validation_executed=true`
- Unexecuted fixture spec remains false/false
- Archive verification of `execution_records/t008_b/execution_summary.json` confirms T008-B pretrained validation executed

Historical `execution_records/t008_b/positive_control.json` is preserved, including the original flag values. Correction record: `execution_records/t008_b/P2_F3_CORRECTION_R1.json`. The earlier T009-A guess about `prepare_task_id` / `paid_execution_authorized` remains in `P2_F3_CORRECTION.json` and is not treated as the reviewer-identified defect.

## F5 — IPR-02 archival

The T009-A-R1 authorization requires the supplied external IPR-02 report to be preserved verbatim and all seven findings to be registered with severities, deadlines, and acceptance criteria.

Search of the authorizing message, repository, Downloads, Desktop, Documents, clipboard, agent stores, GitHub issues/PRs, and prior transcripts did **not** locate a verbatim IPR-02 report. Downloads contains IPR-01 and ITR-01 reviews, not IPR-02.

`reviews/IPR-02.md` remains a placeholder. No reviewer prose was invented. Finding IDs P2-F1–F7 are registered in `reviews/IPR-02-RESPONSE.md`. Original severities, deadlines, and acceptance criteria cannot be copied until the verbatim source is filed. This is an unresolved archival gap, not a completed F5 archive.

## F6 — Reproducibility

R1 provenance is in `execution_records/t009_a_r1/provenance.json`:

- execution commit at record time (pre-commit HEAD)
- working-tree porcelain
- implementation and configuration SHA-256 values
- dependency versions
- execution commands

Original T009-A provenance was not reconstructed. `execution_records/t009_a/prepare_summary.json` still records `git_commit_sha_at_prepare = c5124cdb34362a384a0423d37b63ec4e7c72d207`.

## Restrictions honored

No GPU execution, paid annotation, model inference, scientific interventions, or T010.
