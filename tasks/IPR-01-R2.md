# IPR-01-R2 — Dataset and construct validity remediation

## Prerequisite

IPR-01-R1 independently audited and approved.

Approved commit: `65128471ce3db000c62d80b0a96c0c4ac807c3fd`

Consult: `reviews/IPR-01.md`, `reviews/IPR-01-DESIGN.md`, `reviews/IPR-01-RESPONSE.md`, `RESEARCH_PROTOCOL.md`, `docs/CAUSAL_ESTIMAND_SPEC.md`.

## Objective

Documentation and specification only. Address **F5**, **F7**, **F8**, and the **representation-validity portion of F9**. Correct T008 positive-control scheduling ambiguity. Keep IPR-01 formally uncleared. Do not implement IPR-01-R3 or T005.

Budget: **$0**.

## Deliverables

| Deliverable | Path / action |
| --- | --- |
| Expanded dataset specification | `data/DATASET_SPEC.md` |
| Updated sampling config | `configs/dataset.toml` |
| Source notes | `literature/DATASET_SOURCES.md` |
| Protocol amendments (§3–5, status, unresolved) | `RESEARCH_PROTOCOL.md` |
| Positive-control scheduling clarification | `docs/CAUSAL_ESTIMAND_SPEC.md` (T008); protocol §7/§12 |
| This task record | `tasks/IPR-01-R2.md` |
| Research-lead response updates | `reviews/IPR-01-RESPONSE.md`; Section B of `reviews/IPR-01.md` |
| Status / log updates | `README.md`, `ROADMAP.md`, `CHANGELOG.md`, research log |

Preserve external Section A and `reviews/IPR-01-DESIGN.md` unchanged.

## Restrictions

- No dataset downloads, generation, annotation execution, model downloads, Modal execution, or experiments.
- No paid annotation.
- Do not implement R3 or T005.
- Do not change the approved scientific objective or clear IPR-01.

## Finding remediation mapping

### F5 — Dataset and construct validity (Major)

| Requirement | Acceptance evidence |
| --- | --- |
| Add relaxation (`relaxed`); seven categories × 200 = 1,400 | `DATASET_SPEC` §2–3; `dataset.toml` |
| Partitions 840 / 280 / 280; seven-category topic intersection in T009 | `DATASET_SPEC` §3 |
| Calmness vs relaxation claim narrowing | `DATASET_SPEC` §2; protocol §3 |
| Disjoint denoising neutrals (≤120 discovery); affect-vs-affect preference | `DATASET_SPEC` §3.2 |
| Document neutral vs affective generation prompts | `DATASET_SPEC` §1; `DATASET_SOURCES.md` |
| Semantic topic-contrast and stylistic controls (discovery only) | `DATASET_SPEC` §3.3 |
| Lexical BoW/TF-IDF baseline; residualization; no probe-superiority-as-proof | `DATASET_SPEC` §8.1 |
| Valence–arousal / discriminant / residual analyses; optional auxiliary sample not automatic | `DATASET_SPEC` §8.1 |
| Factorial supplementary 16×6=96; independent feasibility×pressure; functional diagnostics | `DATASET_SPEC` §5 |
| Cross-topic/category duplicate leakage rules | `DATASET_SPEC` §4 |

**Future implementation:** T009 (prepare + QC + human labels), T010–T011 (directions, lexical baseline, optional V–A), T012 (specificity), T017 (claim narrowing at go/no-go).

### F7 — Statistical power (Minor)

| Requirement | Acceptance evidence |
| --- | --- |
| Document ≤100 independent topics | `DATASET_SPEC` §7; protocol §9/§12 |
| Within-topic narratives ≠ independent topics | Same |
| Clustered / topic-permutation inference required | Same |
| No power-adequacy claim before analysis | Same |
| Pre-test options: repartition, more narratives/topic, external families | `DATASET_SPEC` §7 |

**Future implementation:** scientific pilot / T017 power analysis before confirmatory lock.

### F8 — Human label validation (Minor)

| Requirement | Acceptance evidence |
| --- | --- |
| Blinded dual-rater plan across partitions; ≥30/category (210) | `DATASET_SPEC` §6 |
| Seven categories + blend/ambiguous | Same |
| Report α, category-specific, source agreement, ambiguity, per-partition counts | Same |
| Provisional thresholds 0.80 / 80% / 0.67; fail → research-lead review | Same |
| LLM may supplement, not replace; no paid annotation | Same |

**Future implementation:** T009 (or dedicated annotation subtask under later authorization).

### F9 — Representation feasibility (representation-validity portion)

| Requirement | Acceptance evidence |
| --- | --- |
| Held-out-topic decodability at end-of-recurrent-core site | `DATASET_SPEC` §8; protocol §5 |
| Specificity vs lexical/semantic/stylistic/discriminant controls | Same |
| Coda-only detection ⇒ site infeasible | Same |
| Validation failure = feasibility limitation | Protocol §5/§10 |

Architecture mapping of cross-iteration routers remains T006 (architecture portion of F9; not fully closed here).

**Future implementation:** T006 (site map), T011–T012 (decodability gate).

### T008 positive-control scheduling

| Requirement | Acceptance evidence |
| --- | --- |
| Predetermined **engineering** routing intervention independent of the later scientific dataset | `docs/CAUSAL_ESTIMAND_SPEC.md` T008; protocol §7/§12 |
| Scientific calibration may occur in subsequent authorized tasks | Same |

## Status

Independently audited and approved.

Approved commit: `09104ba71628929a172ef29cd52d6ecb5dfb82b9`

**IPR-01 subsequently CLEARED** after R3 and final re-review (`reviews/IPR-01-FINAL.md`).
