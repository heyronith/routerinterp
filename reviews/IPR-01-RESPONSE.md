# IPR-01 research-lead response

**Date:** 2026-12-13  
**Reviewed commit:** `9395445daed6a7f2cad2db6e267cceaac202e9df`  
**External report:** `reviews/IPR-01.md` Section A (verbatim; unchanged)  
**Design review:** `reviews/IPR-01-DESIGN.md` (verbatim; design opinion only, not gate clearance)  
**Gate decision:** **NOT CLEARED**

This file records research-lead dispositions separately from the external Section A text. It does not rewrite or soften the original findings or verdict.

## Scope of remediation cycles

| Scope | Status |
| --- | --- |
| F1–F4 scientific methodology amendments | Implemented in IPR-01-R1; **approved** at `65128471ce3db000c62d80b0a96c0c4ac807c3fd` |
| F5 dataset/construct amendments | Implemented in IPR-01-R2 (documentation only); pending audit |
| F7 power documentation | Implemented in IPR-01-R2; pending audit |
| F8 human label validation plan | Implemented in IPR-01-R2; pending audit |
| F9 representation-feasibility gate | Implemented in IPR-01-R2; architecture mapping remains T006 |
| F6 model strategy / compute policy | Deferred to IPR-01-R3 |
| F10 status consistency (T002-A / T004) | Corrected in IPR-01-R1 |
| F11 related-work record | Deferred |
| Residual F12 items | Partial (T008 engineering positive control clarified in R2); remainder deferred |
| Gate clearance | Not granted |

## Finding dispositions

### F1–F4 — Accept; remediated in R1 (approved)

Evidence: `RESEARCH_PROTOCOL.md`; `docs/CAUSAL_ESTIMAND_SPEC.md`; `tasks/IPR-01-R1.md`. Independently verified via R1 approval at `65128471ce3db000c62d80b0a96c0c4ac807c3fd`.

### F5 · Dataset and construct validity — Accept; remediated in R2 (docs)

Add relaxation (`relaxed`); seven categories / 1,400; disjoint denoising neutrals; affect-versus-affect preference; lexical baseline; semantic/stylistic controls; factorial supplementary design; cross-topic leakage rules; calmness–relaxation claim narrowing.

Evidence: `data/DATASET_SPEC.md`; `configs/dataset.toml`; `literature/DATASET_SOURCES.md`; `RESEARCH_PROTOCOL.md` §§3–5; `tasks/IPR-01-R2.md`.

### F6 · Model strategy — Accept in principle; deferred

Not amended in IPR-01-R2. Remains open Major finding blocking gate clearance → IPR-01-R3.

### F7 · Statistical power — Accept; remediated in R2 (docs)

Document ≤100 independent topics; within-topic narratives are not independent topics; clustered / topic-permutation inference; no power-adequacy claim before pilot analysis; pre-test options recorded.

Evidence: `data/DATASET_SPEC.md` §7; `RESEARCH_PROTOCOL.md` §§4, 9, 12.

### F8 · Human label validation — Accept; remediated in R2 (docs)

Blinded dual-rater plan across partitions; planning sample 210; provisional thresholds; fail → research-lead review; no paid annotation; LLM may supplement only.

Evidence: `data/DATASET_SPEC.md` §6; `configs/dataset.toml` `[human_label_validation]`.

### F9 · Recurrent-core / representation feasibility — Accept partially in R2

Representation-validity portion: end-of-core held-out-topic decodability gate and specificity controls documented. Architecture mapping of cross-iteration routers remains T006.

Evidence: `data/DATASET_SPEC.md` §8; `RESEARCH_PROTOCOL.md` §5; `docs/CAUSAL_ESTIMAND_SPEC.md` T011.

### F10 — Accept; corrected in R1

### F11 — Accept in principle; deferred

### F12 / T008 positive-control scheduling — Clarified in R2

T008 uses a predetermined **engineering** routing intervention independent of the later scientific dataset. Scientific calibration may occur in subsequent authorized tasks.

Evidence: `docs/CAUSAL_ESTIMAND_SPEC.md` T008; `RESEARCH_PROTOCOL.md` §§7, 12.

## Gate

**NOT CLEARED.** External FAIL verdict preserved. Phase 2 remains blocked until remaining Major finding **F6** is remediated and independently verified (and any open Major remediations from R2 are verified).
