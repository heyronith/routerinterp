# Research Protocol

**Status:** T002 approved. T002-A governance amendment implemented; pending independent audit.

**Source:** Research-lead specifications for T002 (methodology) and T002-A (phase-review governance). Do not independently introduce scientific assumptions or modify the research direction.

**T001 approval:** Independently audited and approved. Audited commit: `eb7718b55dcd09b7477a51f6c69ce44c5ffd81f2`.

**T002 approval:** Independently audited and approved. Audited commit: `44b9183aae7aa99c7f173ff0951468133e5e4288`.

Paid compute is not authorized by this protocol. Experimental execution begins only after later authorized tasks and explicit user approval.

---

## 1. Research question

Can high-level affective representations formed in later layers of a recurrent MoE transformer causally modulate earlier-layer expert routing during subsequent recurrent iterations, and does the resulting computation modify the subsequent trajectory of those representations without intermediate token generation?

---

## 2. Hypotheses

Evaluate each hypothesis separately. The complete feedback mechanism requires evidence supporting all three.

- **H1:** Affective representation interventions causally alter subsequent earlier-layer expert routing.
- **H2:** Changes in expert routing mediate subsequent computational effects.
- **H3:** Routing-mediated computation reinforces, suppresses, or stabilizes the original affective representation.

---

## 3. Research scope

- **Primary representations:** desperation and calmness.
- **Secondary exploratory representation:** fear.
- **Non-affective and discriminant controls:** uncertainty, task difficulty, frustration, anxiety, ordinary semantic concepts, and matched random directions.
- Treat desperation and calmness as independently validated representations, not necessarily opposite directions.
- **Pilot candidate:** Lee et al. Looped MoE.
- **Main candidate:** IFM MoE-Huginn.
- Model specifications and checkpoint compatibility remain subject to verification.
- Frozen pretrained model weights.
- Diagnostic probes and representation extraction permitted.
- No claims concerning consciousness or subjective emotional experience.

---

## 4. Dataset strategy

Use the existing Ryan Codrai Emotion Probes dataset as the provisional representation-discovery source, subject to licensing, quality, and contamination audits.

**Provisional sampling** (feasibility estimates, not power calculations):

| Category | Records |
| --- | ---: |
| Desperation | 200 |
| Calmness | 200 |
| Fear | 200 |
| Frustration | 200 |
| Anxiety | 200 |
| Neutral | 200 |
| **Total** | **1,200** |

Supplement with 80–160 AI-relevant evaluation prompts adapted from established research where practical.

Integrate functional validation into suitable held-out diagnostic prompts rather than automatically constructing a third dataset.

Use grouped discovery, validation, and test splits, provisionally 60/20/20. Prevent topic, template, and near-duplicate leakage.

Exact sampling and validation requirements are specified in `data/DATASET_SPEC.md` and `configs/dataset.toml` (T004; pending audit). Until T004 is approved, treat those files as proposed finalization of this provisional section.

---

## 5. Representation validity

Before causal routing experiments:

- Establish generalization across unseen topics.
- Distinguish affect-related representations from lexical cues, semantic topics, and related affective concepts.
- Establish natural activation in relevant circumstances.
- Validate functional consequences independently of routing measurements.
- Calibrate representation measurements across recurrent iterations.
- Establish the proposed representational hierarchy empirically.

A decodable representation alone is insufficient evidence of a functional affective state.

---

## 6. Router instrumentation

Record, where supported:

- Recurrent iteration, layer, and token position.
- Router input activations.
- Router logits and routing weights.
- Selected expert indices.
- Expert outputs and weighted computational contributions.
- Residual-stream activations.
- Subsequent affective representation measurements.

Validate instrumentation against unmodified inference.

---

## 7. Core causal experiments

For identical input tokens, compare four experimental conditions:

- **A. Baseline:** unmodified representation, natural routing.
- **B. Representation intervention:** amplify or suppress the target representation and allow natural routing.
- **C. Route freezing:** apply the same representation intervention while clamping specified subsequent routes to baseline assignments.
- **D. Route replay:** do not intervene directly on the representation; replay the altered routing assignments obtained from condition B.

Specify the intervention locations and recurrent windows. Distinguish clamping expert indices from clamping routing weights.

Use single-shot interventions for primary feedback experiments. Do not repeatedly inject the representation and interpret forced persistence as natural feedback.

Analyze direct representation effects separately from routing-mediated effects.

---

## 8. Experimental controls

Include:

- No-op intervention.
- Norm-matched random activation directions.
- Non-affective semantic directions.
- Router-logit perturbation-matched controls.
- Router-visible and router-null-space analysis where applicable.
- Multiple intervention strengths.
- Identical token sequences across causal conditions.
- Input reinjection and attention-mediated alternative mechanisms.
- Dense recurrent and non-recurrent architecture comparisons where feasible.

Do not select representation directions solely because they maximize routing changes.

---

## 9. Statistical analysis plan

**Primary measurements:**

- Router logit and selection-margin changes.
- Expert assignment changes.
- Routing weight divergence.
- Expert computational contributions.
- Changes in independently measured representation trajectories.
- Route-freezing attenuation and route-replay effects.

Use paired experimental comparisons. Account for clustering by prompt, topic, and scenario template. Do not treat individual tokens as independent experimental samples.

Report effect sizes, confidence intervals, uncertainty, and negative findings.

Estimate variance and feasible sample sizes during exploratory pilot work. Lock confirmatory endpoints, effect-size thresholds, intervention settings, and multiplicity procedures before held-out confirmatory evaluation.

Record all deviations from the protocol.

---

## 10. Interpretation and falsification

- **Representation validation failure:** model or measurement feasibility limitation.
- **Validated representation without routing effects:** evidence against H1 under the tested conditions.
- **Routing changes without mediation:** insufficient support for H2.
- **Routing mediation without affective feedback:** insufficient support for H3.
- **Evidence supporting all three:** support for the proposed mechanism within the tested architecture and experimental conditions.

Do not equate statistical non-significance with evidence of absence. Do not generalize beyond tested models.

---

## 11. Budget and execution gates

- Current task (T002): $0.
- Pilot estimate: $15–30.
- Proposed pilot cap: $40.
- Full project estimate: $250–600.
- No paid compute currently authorized.
- Scaling requires independent pilot review and explicit user approval.

---

## 12. Unresolved methodological decisions

The following remain explicit open items. They must not be filled in by implementation agents without research-lead authorization.

- Exact model identifiers, revisions, and checkpoint compatibility for the Lee et al. Looped MoE pilot candidate and IFM MoE-Huginn main candidate (subject to verification).
- Licensing, quality, and contamination audit **outcomes** for the Ryan Codrai Emotion Probes dataset (T004 records source metadata and QC procedures; execution outcomes remain for T009).
- Exact sampling, grouping, and validation requirements: specified in T004 (`data/DATASET_SPEC.md`); pending research-lead audit of T004.
- Confirmatory sample sizes (current counts are feasibility estimates, not power calculations).
- Intervention locations and recurrent windows.
- Whether route freezing/replay clamps expert indices, routing weights, or both, for each specified window.
- Locked confirmatory endpoints, effect-size thresholds, intervention settings, and multiplicity procedures (after exploratory pilot variance estimation).
- Feasibility of dense recurrent and non-recurrent architecture comparisons.
- Applicability of router-visible and router-null-space analysis (where supported by architecture).
- Selection of 80–160 AI-relevant evaluation prompts and their source adaptations (T004 sets a provisional target of ~96; full prompt list deferred).
- Which held-out diagnostic prompts will carry functional validation.

Until these are resolved in authorized later tasks, they remain unspecified.

---

## 13. Independent phase reviews

This section is a T002-A governance amendment. It does not change hypotheses, experimental conditions, controls, or task numbering T001–T026.

Research-lead audits remain mandatory after every implementation task. An external research agent conducts an independent review after every phase.

| Gate | After | Focus |
| --- | --- | --- |
| IPR-01 | T004 | Novelty, methodology, dataset design, and feasibility |
| IPR-02 | T008 | Architecture mapping, instrumentation, and measurement correctness |
| IPR-03 | T012 | Representation validity and confounding variables |
| IPR-04 | T017 | Causal evidence, statistical validity, and scaling justification |
| IPR-05 | T022 | Replication, robustness, and alternative explanations |
| IPR-06 | T026 | Manuscript claims and reproducibility |

Rules:

- The external reviewer must inspect the actual repository at a specified commit, including relevant code, configurations, tests, logs, artifacts, and primary literature.
- The external reviewer operates in read-only mode.
- Reviews must distinguish verified evidence from reported or inaccessible evidence.
- Findings are classified as Critical, Major, Minor, or Advisory.
- Critical and Major findings must be resolved and independently verified before progression.
- Missing essential evidence blocks progression.
- The research lead evaluates the external findings and documents responses.
- The user retains final authority over research decisions and expenditure.
- No subsequent phase begins until its preceding review gate is cleared.
- No publication release occurs until IPR-06 is cleared.

Procedure, brief, and template: `reviews/`. All six reviews are initially pending. Do not fabricate completed reports.
