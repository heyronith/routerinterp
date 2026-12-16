# Unpaid volunteer-rater protocol (T005-P-R1)

**Status:** Prepared protocol. **Not executed** in this task.  
**Authority:** Preserves independent blinded human label validation from `data/DATASET_SPEC.md` without paid annotation.

## 1. Purpose

Estimate inter-rater reliability and source-label agreement for desperation, relaxation, and discriminant categories, including calmness, on a **validation-partition subset** (or a pre-specified discovery subset if validation texts are not yet materialized). Raters never see model outputs or sealed **test** partition stories. Mandatory execution is deferred for exploratory representation analysis. AI-based annotation is not a substitute for this human protocol.

## 2. Binding constraints

| Rule | Value |
| --- | --- |
| Paid annotation | **Forbidden** |
| Blind to source emotion labels | Yes |
| Blind to model outputs | Yes |
| Minimum design (from dataset spec) | ≥30 narratives/category; ≥210 total; ≥2 independent raters |
| Response set | desperation, calmness, fear, frustration, anxiety, relaxation, neutral, blend_ambiguous |
| LLM labeling | May supplement, **not** replace humans |
| Test partition access | **Forbidden** for this protocol |

## 3. Recruitment (unpaid)

1. Recruit ≥2 adult volunteers with English fluency; document conflicts of interest.
2. Provide written information sheet: purpose, time estimate (~1–2 h), right to withdraw, no compensation, no deception beyond blinding to labels.
3. Collect consent to use ratings for research QC only; no public release of rater identities.

## 4. Materials

1. Sample narratives per `configs/dataset.toml` `[human_label_validation]` minima from **non-test** partitions only.
2. Randomize order; strip emotion fields; assign opaque IDs.
3. Provide category definitions sheet (short behavioral descriptions; no synonym dump that enables trivial matching).

## 5. Rating procedure

1. Independent rating — no discussion between raters until both finish.
2. One primary label from the response set per narrative.
3. Optional confidence (1–5) and free-text note for blend_ambiguous.
4. Submit via offline spreadsheet or local form; hashes of rating files recorded in provenance.

## 6. Analysis (after collection)

| Metric | Provisional planning threshold |
| --- | ---: |
| Primary one-vs-rest α (desperation, relaxation) | 0.80 |
| Source agreement (primary) | 0.80 |
| Other categories α | 0.67 |

Failure → research-lead review; may narrow claims (e.g. relaxation vs calmness). Do **not** use test data to rescue thresholds. Historical discovery semantic-audit thresholds and the failed calmness source-agreement result remain preserved.

## 7. Provenance

Record: protocol version commit, sample ID list hashes, rater IDs (pseudonymous), timestamps, metric outputs. Store under `execution_records/human_labels/` when executed under a later authorized task.
