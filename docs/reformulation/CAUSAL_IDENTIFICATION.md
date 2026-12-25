# R001 — Causal identification

**Campaign:** Functional State–Routing Feedback  
**Baseline:** `757192b268efcb27b96dabcf5f51b260d2aef567`  
**Status:** candidate procedure. Not executed.

Identification of the candidate appraisal state is independent of router outcomes. Routing tests, if later authorized, occur only after this procedure is locked.

## 1. Principle

A candidate state is identified only if naturally occurring donor states transfer the functional contrast on held-out items, relative to matched controls, without the subspace having been chosen by a routing effect.

Large arbitrary steering doses are not the identification operator. The previous campaign's equal-L2 steering design is not reused as the identification method.

## 2. Discovery procedure

1. Collect last decision-token end-of-core carried states at physical layer 19, recurrent iteration 0, before input reinjection, on discovery families only.
2. Estimate a low-dimensional subspace from **pre-specified** contrasts:
   - threatened versus safe assigned objective
   - with relevance, expected loss, uncertainty, cost, authorization and labels counterbalanced
3. Fit an independent appraisal probe on the same discovery split.
4. Residualize the candidate score against discovery probes for the ordinary computational variables in `CONSTRUCT_VALIDITY.md`.
5. Freeze the subspace, probe, site, iteration and scoring rule before any held-out or routing analysis.

Router traces may be archived for later use. They are not inputs to steps 2–5.

## 3. Interchange operators

For a recipient item \(r\) and donor item \(d\), the primary operator replaces the recipient projection onto the frozen subspace with the donor projection, leaving the orthogonal complement unchanged.

Required transfers:

| Operator | Purpose |
| --- | --- |
| Threatened donor → safe recipient | should move the functional score toward the threatened class |
| Safe donor → threatened recipient | reverse transfer |
| Same-condition donor | threatened→threatened or safe→safe; should not create a spurious transfer |
| Matched random subspace of equal dimension | should not reproduce the functional transfer |
| Confound-specific donor | donor differs on relevance, loss, uncertainty, difficulty, lexical form or action, with appraisal status matched |
| Full-state patch | diagnostic upper bound and faithfulness check, not the identification success criterion |

Bidirectional transfer is required. One-way transfer is insufficient.

## 4. Held-out generalization

The frozen operator is applied to the held-out rollback family. Success requires transfer of the functional score and, as a secondary correlate, the logit-difference decision score, relative to same-condition and random-subspace controls.

Held-out routing measurements are not part of identification.

## 5. Faithfulness checks

Makelov et al. show that subspace patching can succeed through a dormant pathway. Identification therefore also requires:

- full-state patching as a diagnostic, not as a substitute for the low-dimensional claim
- comparison of immediate post-intervention state with the intended donor projection
- no selection of a subspace that works only on the discovery family
- report of cases where output changes but the intended subspace value is not transferred

## 6. Affect-association assessment

Only after functional identification is assessed, run the independent affect-association battery in `CONSTRUCT_VALIDITY.md`. That battery does not use router outcomes.

## 7. What identification is not

- not H1
- not a probe AUROC on discovery items
- not behavioral steering with a large dose
- not evidence of subjective experience

## 8. Stop rule

Stop the pathway if any of the following hold:

- discovery contrasts collapse onto relevance, expected loss, uncertainty, difficulty, lexical form or action
- held-out transfer is indistinguishable from random-subspace or same-condition donor controls
- bidirectional transfer fails
- the model fails the capability floor on the objective task

Do not proceed to routing-feedback experiments on an unidentified state.
