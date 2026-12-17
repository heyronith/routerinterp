# Research Protocol

**Status:** Phase 1 complete. IPR-01 **CLEARED**. T005–T008 complete. IPR-02 **CLEARED** under the T009-A research-lead disposition (PASS WITH NON-BLOCKING RECOMMENDATIONS at `c5124cdb34362a384a0423d37b63ec4e7c72d207`). T009-A and T009-A-R1 are accepted with conditions. T009-B dataset finalization and T009-B-R1 scientific dataset remediation are executed. T009 construct-selection amendment is executed pending audit. T010-A implemented extraction infrastructure pending audit. T010-A-R1 prepared pretrained extraction readiness pending audit. T010-A-R2 implemented the executable Modal runner pending audit. T010-A-R3 hardened production lifecycle safety pending audit. T010 attempted the authorized `$1` pretrained extraction smoke test and failed before the six narratives were extracted. T010-R1 corrected the detached launch context at `$0` additional expenditure and did not retry extraction. T010-R2 attempted one additional pretrained smoke execution under a revised `$2` cumulative ceiling while preserving prior expenditure records. The launch failed before detached app creation. No automatic retry. T010-R3 corrected lexicon staging, attempt isolation, and non-compute preflight. T010-R4 attempted one pretrained smoke execution under a `$3` cumulative planning budget. The job failed at checkpoint provenance before the six narratives were extracted. No automatic retry. T010-R5 corrects checkpoint-provenance propagation without authorizing additional paid execution. T010-R6 attempted one pretrained smoke execution of the corrected pipeline under a `$4` cumulative planning budget. The job failed before the six narratives were extracted. No automatic retry. T010-R7 corrected remote packaging and passed CPU integration on the GPU image layout. T010-R8 executed one pretrained smoke on that validated pipeline and extracted 48 activation vectors of dimension 1,536. The full extraction run remains disabled.

**Source:** Research-lead specifications through IPR-01 gate clearance. Do not independently introduce scientific assumptions or modify the research direction.

**T001 approval:** Independently audited and approved. Audited commit: `eb7718b55dcd09b7477a51f6c69ce44c5ffd81f2`.

**T002 approval:** Independently audited and approved. Audited commit: `44b9183aae7aa99c7f173ff0951468133e5e4288`.

**T002-A approval:** Independently audited and approved. Audited commit: `12eeeed134fd3b6981ff33441d693acc3e198450`.

**T003 family approval:** Independently audited and approved. Final commit: `55a89983054b2dd4c9c020cf8fccd8134639ead3`.

**T004 approval:** Specification independently audited with the Phase 1 foundation review at commit `9395445daed6a7f2cad2db6e267cceaac202e9df`. Construct amendments under IPR-01-R2 update `data/DATASET_SPEC.md` and `configs/dataset.toml`.

**IPR-01-R1 approval:** Independently audited and approved. Audited commit: `65128471ce3db000c62d80b0a96c0c4ac807c3fd`.

**IPR-01-R2 approval:** Independently audited and approved. Audited commit: `09104ba71628929a172ef29cd52d6ecb5dfb82b9`.

**IPR-01-R3 approval:** Independently audited and approved. Audited commit: `308b13fd0039367561d3b571fc5e0687851dec4c`.

**IPR-01:** Original external FAIL preserved in `reviews/IPR-01.md` Section A. Design review: `reviews/IPR-01-DESIGN.md`. Final re-review: `reviews/IPR-01-FINAL.md` (**PASS WITH NON-BLOCKING RECOMMENDATIONS**). Research-lead response: `reviews/IPR-01-RESPONSE.md` and Section B of `reviews/IPR-01.md`. Gate **CLEARED**.

Paid compute is not authorized by this protocol. Experimental execution begins only after later authorized tasks and explicit user approval. No paid annotation is authorized. Clearing IPR-01 does **not** authorize T005 or any spend.

Detailed causal estimands: `docs/CAUSAL_ESTIMAND_SPEC.md`. Dataset rules: `data/DATASET_SPEC.md`. Model strategy: `docs/MODEL_SPEC.md` / `configs/model.toml`. Compute feasibility: `docs/COMPUTE_FEASIBILITY.md`. Related work: `literature/RELATED_WORK.md`. Distinctions between verified facts, provisional settings, estimates, and deferred requirements are mandatory.

---

## 1. Research question

Can high-level affective representations formed in later layers of a recurrent MoE transformer causally modulate earlier-layer expert routing during subsequent recurrent iterations, and does the resulting computation modify the subsequent trajectory of those representations without intermediate token generation?

---

## 2. Hypotheses

Evaluate each hypothesis separately. The complete feedback mechanism requires evidence supporting all three. Decision rules below incorporate IPR-01-R1 (F1–F4). Affect-specific claims require evidence beyond generic perturbation magnitude.

- **H1 (routing specificity):** Affective representation interventions causally alter subsequent earlier-layer expert routing under primary equal-L2 scaling at the intervention site. **Magnitude superiority** is judged against isotropic random, covariance-shaped random (discovery-only), and non-affective semantic controls. **Discriminant-pattern specificity** is judged via natural correspondence and pattern distinctness relative to discriminant affective directions (discriminants need not be beaten on magnitude alone; IPR-01-F-N2, finalize before T013). Natural contrasts use the same router window, iteration, and token policy as the intervention. Generic routing sensitivity alone is insufficient for H1 support.
- **H2 (controlled routing mediation):** Changes in expert routing mediate subsequent computational effects under the controlled contrasts of conditions A–D. Support requires meaningful evidence from **both** the routing-mediated contrast **B−C** and the routing replay contrast **D−A**, each relative to matched control interventions, with replay reproducing relevant aspects of the original downstream change. These are controlled intervention estimands, not automatically natural causal mediation estimates.
- **H3 (directional feedback):** Routing-mediated computation produces a **signed** effect on an independently measured affective representation readout. Let M(k)=B(k)−C(k). The **odd** component [M(+k)−M(−k)]/2 classifies reinforcement (positive), suppression (negative), or evidence against meaningful directional feedback (practically equivalent to zero) within tested conditions. The **even** component is a sign-independent bias and must not be classified as reinforcement or suppression. **Stabilization** (reduced iteration-to-iteration volatility while preserving magnitude relative to baseline and matched controls) is a **separate secondary hypothesis**, not an automatic H3 success mode.

Primary test order for H3: two-sided control-relative feedback test, then directional classification. Distinguish supported, contradicted, and inconclusive outcomes. Do not interpret nonsignificance alone as evidence of absence.

---

## 3. Research scope

- **Primary representations:** desperation and relaxation.
- **Principal target:** desperation.
- **Secondary exploratory representation:** fear.
- **Same-quadrant discriminant:** calmness (`calm`).
- **Non-affective and discriminant controls:** uncertainty, task difficulty, frustration, anxiety, calmness, ordinary semantic concepts (including discovery-only topic-contrast and stylistic directions), matched random directions, and neutral evaluation controls.
- Treat desperation and relaxation as independently validated representations, not necessarily opposite directions.
- If relaxation cannot be distinguished empirically from calmness, restrict claims to the validated broader construct (e.g. low-arousal positive affect). Do not present that outcome as successful relaxation-specific validation.
- This primary-pair amendment is discovery-informed by the failed discovery semantic-label audit. It is not confirmatory construct validation. Justification, selection bias, and functional-interpretation differences: `docs/T009_CONSTRUCT_SELECTION.md`.
- **Execution model (IPR-01-R3):** `IFM/LoopedLM-P1-moe-huginn-500b` for engineering validation, exploratory scientific pilot, and confirmatory experiments. Stages are distinguished by purpose, data partitions, and methodological locks — not by swapping pretrained models.
- **Removed from planned execution:** Lee et al. Looped MoE (not used as pilot, tooling base, or go/no-go model).
- **Optional robustness only:** Huginn 336B-token checkpoint (within-architecture); Phase 5 control architectures as documented in `docs/MODEL_SPEC.md` (not automatically authorized).
- **Inexpensive engineering fixture:** tiny randomly initialized Huginn from the same architecture class; do not integrate another pretrained model for tooling.
- Preferred compute planning stack: H100 80 GB with FlashAttention 3; H200 fallback. See `docs/COMPUTE_FEASIBILITY.md`. **$0 authorized.**
- Frozen pretrained model weights.
- Diagnostic probes and representation extraction permitted.
- No claims concerning consciousness or subjective emotional experience.
- Project name `routerinterp` collides with Lasy et al. RouterInterp; **pre-publication rename required** (no rename in R3).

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
| Relaxation | 200 |
| Neutral | 200 |
| **Primary total** | **1,400** |

Additional provisional discovery-only neutrals (up to **120**) may be allocated for denoising and neutral-reference estimation, recorded separately from the 1,400 primary narratives and kept disjoint from neutral evaluation controls. Prefer affect-versus-affect contrasts when estimating primary directions. Neutral and affective narratives use different generation prompts (documented in `data/DATASET_SPEC.md`).

Topic-grouped discovery / validation / test splits: **60 / 20 / 20** topics → **840 / 280 / 280** primary narratives. Recompute seven-category topic intersection in T009. Prevent exact and near-duplicate leakage across all topics and categories; freeze QC before model-based analysis.

Supplement with approximately **96** AI-relevant evaluation prompts in a feasibility × pressure factorial design (16 matched families × 6 cells), within the approved 80–160 range. Define difficulty and uncertainty controls from discovery families only. Record baseline next-token entropy as a computational uncertainty diagnostic (not a post-intervention pretreatment covariate). Integrate functional validation into suitable held-out diagnostic prompts rather than automatically constructing a third dataset.

The source provides at most **100 independent topics**. Do not treat within-topic narratives as independent topics. Do not claim confirmatory power adequacy before a pilot-based power analysis. Require clustered or topic-level permutation inference for confirmatory tests.

Exact sampling, QC, human-label validation, supplementary design, and leakage rules: `data/DATASET_SPEC.md` and `configs/dataset.toml` (T004 + IPR-01-R2).

---

## 5. Representation validity

Before causal routing experiments:

- Establish generalization across unseen topics.
- Distinguish affect-related representations from lexical cues, semantic topics, stylistic factors, and related affective concepts (including relaxation vs calmness). T011 requires lexical, stylistic, topic, VAD, and discriminant-specificity controls.
- Establish a discovery-only bag-of-words or TF-IDF lexical baseline and compare it to probe performance on unseen topics; assess residual affective information after controlling for lexical features. Probe superiority alone is not proof of a functional state.
- Specify valence–arousal measurement, discriminant comparisons, and residualized analyses. A wider auxiliary emotion sample for valence–arousal subspace estimation may be considered in T010–T011 and is **not** an automatic expansion.
- Establish natural activation in relevant circumstances.
- Validate functional consequences independently of routing measurements.
- Calibrate representation measurements across recurrent iterations.
- Establish the proposed representational hierarchy empirically.
- **Feasibility gate (F9 representation portion):** require held-out-topic decodability of target constructs at the end-of-recurrent-core intervention site, with specificity against lexical, semantic, stylistic, and discriminant controls. If a representation is detectable only in non-recurrent output layers, the proposed cross-iteration intervention is not scientifically feasible at that site.

A decodable representation alone is insufficient evidence of a functional affective state.

For H3 and related trajectory readouts, use an independently fitted representation probe trained on discovery data and distinct from the intervention-direction estimation procedure. Representation-validation failure is a feasibility limitation, not a falsification of the feedback mechanism.

Blinded dual-rater human label validation across partitions is specified in `data/DATASET_SPEC.md` §6 (provisional thresholds; no paid annotation authorized). Mandatory human annotation is deferred for exploratory representation analysis. AI-based annotation, including the discovery semantic-label audit, is not human validation.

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
- Require a mandatory positive control using a predetermined **engineering** router-logit intervention that is **independent of the later scientific dataset**. Demonstrate in T008 that the mediation and replay pipeline detects the deliberately induced effect before interpreting scientific null results. Scientific calibration of related settings may occur in subsequent authorized tasks and must not block the T008 engineering demonstration.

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

Use paired experimental comparisons. Account for clustering by prompt, topic, and scenario template. Do not treat individual tokens or random directions as independent experimental samples (prompts). Do not treat additional narratives within one topic as equivalent to additional independent topics (source cap: 100 topics). Require small-sample-appropriate clustered inference or topic-level permutation methods for confirmatory tests.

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

- Current task (IPR-01 gate clearance): $0.
- Engineering + scientific pilot GPU-cost planning range: see `docs/COMPUTE_FEASIBILITY.md` (order ~$4–34 for early stages under transparent assumptions; **wide uncertainty**).
- Proposed pilot cap: **$40** (retained until measured throughput justifies revision; not authorization).
- Full project planning estimate: **$250–600** (retained; not authorization).
- No paid compute currently authorized.
- No paid annotation currently authorized.
- Scaling requires independent pilot review and explicit user approval.

---

## 12. Unresolved methodological decisions

The following remain explicit open items. They must not be filled in by implementation agents without research-lead authorization.

- Exact xLLM environment lock (Python/PyTorch/FA3 build) and H100 FA3 compatibility verification (T005). Shard content hashes re-check at download.
- Empirical architecture map and intervention/readout windows (T006); anticipated 8/12/8 sandwich and layer-19 end-of-core site are documented in `docs/MODEL_SPEC.md` but not yet empirically instrumented.
- Row-independent state-init patch design and validation if batching is required (T005/T008); batch-1 is the reference.
- Licensing, quality, and contamination audit **outcomes** for the Ryan Codrai Emotion Probes dataset (execution outcomes remain for T009).
- Exact clamp windows after T006; provisional coverage threshold 80%.
- Final confirmatory sample sizes and committed power analysis with topic design effect.
- Locked confirmatory endpoints, effect-size / equivalence thresholds, intervention settings, ensemble sizes, stabilization window, and multiplicity procedures (tagged commit before test access).
- Which Phase 5 replication controls to authorize after the primary pilot (candidates documented; none automatic).
- Applicability of router-visible and router-null-space analysis; router-alignment-matched controls remain secondary.
- Final list of ~96 supplementary prompts, templates, answer keys, and licenses.
- Which held-out diagnostic prompts will carry which functional validation.
- Allowable natural-range violation rate per strength level.
- T008 engineering positive-control expert set and bias magnitude.
- Exact synonym lists, near-duplicate threshold freeze, and duplicate-cluster partition-conflict rule before T009.
- Human annotation execution (specified; not authorized; deferred for exploratory representation analysis).
- Empirical relaxation vs calmness distinguishability and any claim narrowing.
- Discovery-informed selection bias from replacing calmness with relaxation as the second primary representation.
- Whether to authorize a wider auxiliary emotion sample for valence–arousal subspace estimation.
- Pre-publication project rename (name collision with Lasy et al. RouterInterp).
- **IPR-01-F-N2 (before T013):** lock residual magnitude-versus-discriminant operational details and matched natural-contrast recipe if any ambiguity remains after instrumentation.
- **IPR-01-F-N3 (before T016 and T017 lock):** define replay fidelity metrics; state H3 readout orientation (positive toward target affect) and +k = amplification.
- **IPR-01-F-N6 (before T010):** valence–arousal rating-source use is finalized as word-level NRC VAD Lexicon v2.1 matching, word coverage, and discovery-only residualization (`docs/T009_VAD_WORD_LEVEL.md`; T009-B-R1 verification in `docs/T009_B_R1_VALENCE_AROUSAL.md`). Keep Ye et al. and H200 attributions accurate. T010 remains unauthorized.
- **Confirmatory sequencing (IPR-01-F-N4):** T017 produces scientific pilot conclusions and a **tagged confirmatory protocol lock** with the test partition still sealed. **IPR-04** independently reviews that lock. The confirmatory test partition opens only in **T020**, after IPR-04 clearance.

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

Procedure, brief, and template: `reviews/`. Do not fabricate completed reports. Preserve external Section A text verbatim when filing. IPR-01 is **CLEARED**; original FAIL Section A and final PASS re-review are both preserved.
