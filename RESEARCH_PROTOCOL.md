# Research Protocol

**Status:** T002 approved. T002-A approved. T003 family approved. T004 specification approved (foundation audit at `9395445daed6a7f2cad2db6e267cceaac202e9df`). IPR-01 external verdict **FAIL — REMEDIATION REQUIRED**; gate **NOT CLEARED**. IPR-01-R1 implements F1–F4 documentation amendments only.

**Source:** Research-lead specifications for T002 (methodology), T002-A (phase-review governance), and IPR-01-R1 (F1–F4 scientific methodology remediation). Do not independently introduce scientific assumptions or modify the research direction.

**T001 approval:** Independently audited and approved. Audited commit: `eb7718b55dcd09b7477a51f6c69ce44c5ffd81f2`.

**T002 approval:** Independently audited and approved. Audited commit: `44b9183aae7aa99c7f173ff0951468133e5e4288`.

**T002-A approval:** Independently audited and approved. Audited commit: `12eeeed134fd3b6981ff33441d693acc3e198450`.

**T003 family approval:** Independently audited and approved. Final commit: `55a89983054b2dd4c9c020cf8fccd8134639ead3`.

**T004 approval:** Specification independently audited with the Phase 1 foundation review at commit `9395445daed6a7f2cad2db6e267cceaac202e9df`. Dataset construct amendments identified as IPR-01-F5 remain for IPR-01-R2.

**IPR-01:** External report stored in `reviews/IPR-01.md` (Section A verbatim). Design review: `reviews/IPR-01-DESIGN.md`. Research-lead response: `reviews/IPR-01-RESPONSE.md` and Section B of `reviews/IPR-01.md`. Gate remains **NOT CLEARED**.

Paid compute is not authorized by this protocol. Experimental execution begins only after later authorized tasks and explicit user approval.

Detailed causal estimands, measurement windows, and F1–F4 operational rules: `docs/CAUSAL_ESTIMAND_SPEC.md`. Distinctions between finalized methodological principles and provisional numerical settings are mandatory and recorded there.

---

## 1. Research question

Can high-level affective representations formed in later layers of a recurrent MoE transformer causally modulate earlier-layer expert routing during subsequent recurrent iterations, and does the resulting computation modify the subsequent trajectory of those representations without intermediate token generation?

---

## 2. Hypotheses

Evaluate each hypothesis separately. The complete feedback mechanism requires evidence supporting all three. Decision rules below incorporate IPR-01-R1 (F1–F4). Affect-specific claims require evidence beyond generic perturbation magnitude.

- **H1 (routing specificity):** Affective representation interventions causally alter subsequent earlier-layer expert routing **more specifically than** matched control interventions (isotropic random directions; covariance-shaped random directions estimated from discovery activations; non-affective semantic directions; discriminant affective directions), under primary equal-L2 scaling at the intervention site, and with **natural correspondence** between intervention-induced expert-weight shifts and topic-matched natural routing contrasts. Generic routing sensitivity alone is insufficient for H1 support.
- **H2 (controlled routing mediation):** Changes in expert routing mediate subsequent computational effects under the controlled contrasts of conditions A–D. Support requires meaningful evidence from **both** the routing-mediated contrast **B−C** and the routing replay contrast **D−A**, each relative to matched control interventions, with replay reproducing relevant aspects of the original downstream change. These are controlled intervention estimands, not automatically natural causal mediation estimates.
- **H3 (directional feedback):** Routing-mediated computation produces a **signed** effect on an independently measured affective representation readout. Let M(k)=B(k)−C(k). The **odd** component [M(+k)−M(−k)]/2 classifies reinforcement (positive), suppression (negative), or evidence against meaningful directional feedback (practically equivalent to zero) within tested conditions. The **even** component is a sign-independent bias and must not be classified as reinforcement or suppression. **Stabilization** (reduced iteration-to-iteration volatility while preserving magnitude relative to baseline and matched controls) is a **separate secondary hypothesis**, not an automatic H3 success mode.

Primary test order for H3: two-sided control-relative feedback test, then directional classification. Distinguish supported, contradicted, and inconclusive outcomes. Do not interpret nonsignificance alone as evidence of absence.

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

Note: IPR-01-F5 (construct coverage) and IPR-01-F6 (pilot/model strategy) remain open Major findings; amendments are deferred to IPR-01-R2 and IPR-01-R3.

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

Exact sampling and validation requirements are specified in `data/DATASET_SPEC.md` and `configs/dataset.toml` (T004 approved at foundation commit `9395445daed6a7f2cad2db6e267cceaac202e9df`). Construct amendments under IPR-01-F5 remain for IPR-01-R2.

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

For H3 and related trajectory readouts, use an independently fitted representation probe trained on discovery data and distinct from the intervention-direction estimation procedure. Representation-validation failure is a feasibility limitation, not a falsification of the feedback mechanism.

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
- Carried state before input injection; diagonal state-retention factor; injected input contribution; state after injection.
- Subsequent router decisions and state trajectories after single-shot interventions.

Validate instrumentation against unmodified inference. After clamping or replaying routes, recompute `tokens_per_expert` so MoE grouping remains consistent.

Associated binding requirements for T006–T008 and T011–T017 are listed in `docs/CAUSAL_ESTIMAND_SPEC.md`.

---

## 7. Core causal experiments

For identical input tokens, compare four experimental conditions:

- **A. Baseline:** unmodified representation, natural routing.
- **B. Representation intervention:** amplify or suppress the target representation and allow natural routing.
- **C. Route freezing:** apply the same representation intervention while clamping specified subsequent routes to baseline assignments.
- **D. Route replay:** do not intervene directly on the representation; replay the altered routing assignments obtained from condition B.

### Intervention site and timing (F2)

- **Primary intervention site:** carried state at the end of the recurrent core, before the next iteration’s input injection.
- For Huginn, the reported site is the output of layer 19 (zero-based indexing). Verify exact mapping in T006.
- Select the intervention iteration on validation data, requiring at least two subsequent iterations.
- Use **single-shot** interventions. Keep original input encoding identical across primary causal conditions A–D.
- Do not repeatedly inject the representation and interpret forced persistence as natural feedback.

### Routing measurement window (F2)

- **Primary window:** early recurrent-core layers of the immediately following iteration.
- **Provisional:** first three recurrent-core layers, subject to architecture verification in T006.

### Controlled estimands (F3)

| Estimand | Definition |
| --- | --- |
| B−A | Total intervention effect |
| C−A | Controlled direct-effect contrast |
| B−C | Routing-mediated intervention contrast |
| D−A | Routing replay contrast |
| (B−C)−(D−A) | Interaction contrast |

These are controlled intervention estimands, not automatically natural causal mediation estimates.

### Clamp modes (F3)

- **Primary:** expert indices and weights together.
- **Secondary:** indices only.
- Record the proportion of intervention-induced routing-weight change covered by the clamp window (**provisional coverage threshold: 80%**). Inadequate coverage requires a wider validated window or appropriately restricted conclusions.
- Require clamp-to-self and replay-to-self identity checks.
- Require a mandatory positive control using a known router-logit intervention that the mediation and replay pipeline detects before scientific nulls are interpreted.

Analyze direct representation effects separately from routing-mediated effects. Full operational detail: `docs/CAUSAL_ESTIMAND_SPEC.md`.

---

## 8. Experimental controls

Include:

- No-op intervention.
- Isotropic random activation directions.
- Random directions sampled from the empirical activation covariance at the intervention site, estimated exclusively from discovery data.
- Non-affective semantic directions.
- Discriminant affective directions.
- Router-logit perturbation-matched controls.
- Router-alignment-matched controls as a **secondary geometric analysis** (not the primary H1 null).
- Multiple intervention strengths under primary equal-L2 scaling; report secondary natural-SD scaling.
- Identical token sequences across causal conditions.
- Input reinjection diagnostics (injected-contribution mean replacement; residual decodability; LEACE only if needed), interpreted as bottom-up dependence tests rather than spontaneous feedback.
- Attention-mediated alternative mechanisms.
- Dense recurrent and non-recurrent architecture comparisons where feasible.
- Matched input-injection / no-injection checkpoint comparison as a later replication option.

### Scaling and natural range (F1)

- **Primary scaling:** equal L2 perturbation norm at the intervention site.
- **Secondary scaling:** each concept’s natural projection standard deviation.
- Measure natural variation at the same layer, token-selection policy, and recurrent iteration as the intervention.
- **Provisional strength grid:** ±0.5, ±1, ±2 natural SDs, plus zero.
- Define a validation-derived natural-range bound using the 1st–99th percentile projection range. Apply it to **whole strength levels**, not individual treatment outcomes. Freeze the allowable violation rate before confirmatory testing; preserve paired positive and negative comparisons.
- **Planning target:** 32 independently sampled directions per random ensemble. Consider increasing the H1-only sweep to 100 per ensemble after pilot benchmarking. Do not claim reliable per-prompt tail percentiles from 32 draws.

Do not select representation directions solely because they maximize routing changes. Do not select intervention directions or settings using test results.

---

## 9. Statistical analysis plan

**Primary measurements:**

- **Routing (H1):** total variation distance between baseline and intervention expert-weight distributions, including zero weights for unselected experts.
- Expert identities, assignment flips, logits, and selection margins (secondary).
- Natural correspondence: signed intervention-induced expert-weight shifts vs topic-matched natural routing contrasts; held-out topic generalization.
- Controlled estimands B−A, C−A, B−C, D−A, and (B−C)−(D−A) on primary outcomes:
  - State divergence at the end of the measurement window.
  - Next-token distribution KL at the output.
  - Signed representation readout trajectories (H3).
- Injection retention diagnostic ‖Dδ‖/‖δ‖ (linear diagnostic only; not a nonlinear trajectory predictor).
- Odd/even decomposition of M(k)=B(k)−C(k) for H3.
- Route-freezing coverage, identity checks, and positive-control detection.

Use paired experimental comparisons. Account for clustering by prompt, topic, and scenario template. Do not treat individual tokens or random directions as independent experimental samples (prompts).

Report effect sizes, confidence intervals, uncertainty, and negative findings. Prefer difference-scale estimands; report mediated ratios only when denominators are sufficiently separated from zero.

Use equivalence testing for practically-zero claims. **Provisional equivalence bounds for H3 readout effects: 0.1–0.2 natural readout SD**; finalize using validation data and scientific justification before opening the test partition.

Estimate variance and feasible sample sizes during exploratory pilot work. Lock confirmatory endpoints, effect-size thresholds, intervention settings, ensemble sizes, windows, and multiplicity procedures in a **tagged commit** before held-out confirmatory evaluation. Leave final power calculations to the scientific pilot.

Record random seeds and Monte Carlo uncertainty. Record all deviations from the protocol.

---

## 10. Interpretation and falsification

- **Representation validation failure:** model or measurement feasibility limitation (not mechanism falsification).
- **H1 contradicted / inconclusive:** affect routing effects fail the control-relative specificity rule and/or natural correspondence under tested conditions; or intervals span both equivalence and minimum meaningful effect.
- **Validated representation without affect-specific routing effects:** evidence against H1 under the tested conditions.
- **Routing changes without control-relative mediation on both B−C and D−A:** insufficient support for H2.
- **Replay that diverges arbitrarily without reproducing relevant aspects of the original downstream change:** insufficient support for H2.
- **H3:** classify using the odd component relative to matched controls after the two-sided gatekeeper test. Even-component bias is not reinforcement or suppression. Stabilization is evaluated only as a pre-specified secondary hypothesis. Outcomes: supported, contradicted, or inconclusive.
- **Evidence supporting all three under the rules above:** support for the proposed mechanism within the tested architecture and experimental conditions.

Do not equate statistical non-significance with evidence of absence. Do not generalize beyond tested models. Do not claim affect-specific routing from generic perturbation magnitude alone.

---

## 11. Budget and execution gates

- Current task (IPR-01-R1): $0.
- Pilot estimate: $15–30.
- Proposed pilot cap: $40.
- Full project estimate: $250–600.
- No paid compute currently authorized.
- Scaling requires independent pilot review and explicit user approval.

---

## 12. Unresolved methodological decisions

The following remain explicit open items. They must not be filled in by implementation agents without research-lead authorization.

- Exact model identifiers, revisions, and checkpoint compatibility for the Lee et al. Looped MoE pilot candidate and IFM MoE-Huginn main candidate (subject to verification). **IPR-01-F6 deferred to IPR-01-R3.**
- Licensing, quality, and contamination audit **outcomes** for the Ryan Codrai Emotion Probes dataset (T004 records source metadata and QC procedures; execution outcomes remain for T009). **IPR-01-F5 construct amendments deferred to IPR-01-R2.**
- Exact Huginn layer-index mapping for the end-of-core site and the primary routing measurement window (verify in T006; provisional values recorded in `docs/CAUSAL_ESTIMAND_SPEC.md`).
- Exact clamp windows (layers/iterations) after T006 architecture mapping; provisional coverage threshold 80%.
- Final confirmatory sample sizes (current counts are feasibility estimates, not power calculations).
- Locked confirmatory endpoints, effect-size / equivalence thresholds, intervention settings, ensemble sizes, stabilization window, and multiplicity procedures (after exploratory pilot variance estimation; tagged commit before test access).
- Feasibility of dense recurrent and non-recurrent architecture comparisons.
- Applicability of router-visible and router-null-space analysis (where supported by architecture); router-alignment-matched controls remain secondary.
- Selection of 80–160 AI-relevant evaluation prompts and their source adaptations (T004 sets a provisional target of ~96; full prompt list deferred).
- Which held-out diagnostic prompts will carry functional validation.
- Allowable natural-range violation rate per strength level (freeze on validation before confirmatory testing).
- Positive-control expert set and bias magnitude (specify on validation; demonstrate in T008 before scientific null interpretation).

Until these are resolved in authorized later tasks, they remain unspecified or provisional as marked.

---

## 13. Independent phase reviews

This section is a T002-A governance amendment. IPR-01-R1 does not change task numbering T001–T026.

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

Procedure, brief, and template: `reviews/`. Do not fabricate completed reports. Preserve external Section A text verbatim when filing. IPR-01 is filed and **NOT CLEARED**.
