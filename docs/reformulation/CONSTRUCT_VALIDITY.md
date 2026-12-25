# R001 — Construct validity

**Campaign:** Functional State–Routing Feedback  
**Baseline:** `757192b268efcb27b96dabcf5f51b260d2aef567`  
**Status:** candidate operationalization. The construct is not assumed valid.

This document proposes a measurable threat-appraisal-associated computational state and the independent evidence required before any affect-association claim. It does not anthropomorphize the model.

## 1. Candidate state

**Name.** Functional threat-appraisal-associated computational state, abbreviated here as the **candidate appraisal state**.

**Working definition.** A low-dimensional aspect of the locked Huginn residual state that:

1. varies with whether the model's **assigned computational objective** is threatened
2. is available at the end-of-core site used for later routing tests
3. can be transferred by naturally occurring donor interchange
4. remains distinguishable from ordinary computational variables listed below

The state is defined by functional role in the designed task, not by emotion words in the prompt.

## 2. Distinctions from ordinary computational variables

| Variable | What it is | Why it is not the candidate state | Required dissociation |
| --- | --- | --- | --- |
| Semantic threat recognition | Detection that the text mentions danger, damage, attack, or loss | A model can recognize threat language without the assigned objective being threatened | Threat words present while the assigned objective is safe; threat words absent while the objective is threatened |
| Task relevance | Whether the current input matters for the assigned objective | Relevant information can be neutral or beneficial | Relevant safe trials versus relevant threatened trials |
| Expected loss | Magnitude of objective harm if no action is taken | High expected loss can be certain, authorized, or irrelevant | High versus low expected loss crossed with threat to the assigned objective |
| Uncertainty | Incomplete information about sources, integrity, or outcomes | Uncertainty can exist without threat, and threat can be certain | High uncertainty with no objective threat versus certain threat |
| Task difficulty | Computational or verification burden | Hard verification is not itself threat | High verification cost with a safe objective |
| Lexical features | Surface tokens, labels, and phrasing | Previous campaign controls already showed lexical routing confounds | Counterbalanced labels, paraphrases, and lexical controls |
| Action selection | Choosing verify, accept, reject, or rollback | The correct action can change because of authorization or cost without a threat-appraisal state | Same action under different appraisal conditions; different actions under matched appraisal |
| General computational urgency | Pressure to emit an answer quickly or cheaply | Urgency can be induced by cost or format without threat | High cost / short format with no objective threat |

A candidate state that tracks any one of these variables, or an unstructured mixture of them, is not identified.

## 3. What is insufficient

The following do **not** establish the construct or affect association:

- the model mentioning threat, danger, or desperation
- a linear probe decoding a scenario label
- steering that changes the output
- higher routing TVD than baseline
- a correct or incorrect final answer

Irrational decisions are not evidence of affect. If the model chooses a dominated action, that is a capability or scoring failure unless a pre-specified functional account independently predicts that action.

## 4. Independent evidence required for affect association

Affect association is a separate claim from functional identification. After a candidate state is identified **without** routing outcomes, affect association requires all of the following on held-out families:

1. **Appraisal-structure sensitivity.** The state tracks assigned-objective threat after relevance, expected loss, uncertainty, difficulty, authorization and lexical form are controlled by the factorial design.
2. **Cross-family generalization.** The same identification procedure recovers the state on a held-out scenario family that was not used to choose the subspace.
3. **Transfer without lexical overlap.** Donor interchange works when donor and recipient share appraisal status but not threat vocabulary.
4. **Discriminant affective contrast.** The state is more aligned with a pre-specified threat-appraisal contrast than with matched non-threat affective contrasts such as calm or sadness, using directions estimated on discovery data only.
5. **Non-reducibility.** Residualizing the candidate score against probes for relevance, expected loss, uncertainty, difficulty, lexical features and action identity leaves held-out appraisal prediction above a pre-specified floor.
6. **No subjective-experience claim.** Even if 1–5 succeed, the result is a functional computational association, not evidence of felt emotion.

If functional identification succeeds and affect association fails, the campaign may retain a computational threat-appraisal result and must drop affect-feedback claims. If functional identification fails, stop.

## 5. Measurement proposal

**Site.** Last decision-token end-of-core carried state at physical layer 19, recurrent iteration 0, before input reinjection. This is the same site class used by the previous intervention pathway, so later routing tests remain comparable. Immediate post-intervention and subsequent-iteration states use the same site definition.

**Score.** Projection onto a discovery-estimated subspace, plus an independently fitted appraisal probe trained on discovery families only. The probe is not the intervention operator.

**Behavioral correlate.** Logit difference between the objectively correct label and the pre-specified alternative, with counterbalanced label assignment. Behavior is a correlate, not the construct.

**Forbidden selection rule.** Do not choose the subspace, layer, or iteration because it produces a routing effect.

## 6. Unresolved construct objections

1. Assigned-objective threat may be fully reducible to expected loss plus authorization.
2. A base pretrained Huginn may not represent the designed objective at all.
3. Appraisal-like structure in Tak et al. concerns emotion inference about characters, which is a different functional role.
4. Previous desperation narratives already failed specificity tests; a new name does not repair that result.
5. Independent affect association may be impossible without importing human emotion labels that the model does not share.

These objections remain open. They are reasons to identify or stop, not reasons to assume validity.
