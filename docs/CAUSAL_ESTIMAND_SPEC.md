# Causal estimand and measurement specification

**Status:** Authorized methodological amendment under IPR-01-R1 (documentation only); **amended T005-P-R1** (hypothesis roles, power, efficiency gates).  
**Reviewed foundation commit:** `9395445daed6a7f2cad2db6e267cceaac202e9df`  
**Authority:** Research-lead instruction for IPR-01-R1, incorporating essential modifications from `reviews/IPR-01-DESIGN.md`; T005-P-R1 binding decisions.  
**Does not clear IPR-01.**

This document operationalizes F1–F4. It does **not** change the primary research question. It does **not** introduce scientific assumptions beyond the authorized remediation text.

## Hypothesis roles (T005-P-R1 amendment)

| Hypothesis | Role | Gate |
| --- | --- | --- |
| **H1** | **Confirmatory**, subject to adequate power | Power sim + pilot variance lock before test access |
| **H2** | **Confirmatory**, gated on H1 | Do not open H2 confirmatory if H1 fails power/go gate |
| **H3** | **Pre-registered exploratory** | Report with exploratory multiplicity; not a confirmatory claim |

**Preserved:** conditions A–D; estimands B−A, C−A, **B−C**, **D−A**, (B−C)−(D−A); replay fidelity requirements; routing-window coverage; natural correspondence; injection-dependence diagnostics; odd/even F4 decomposition; essential controls (random, semantic, discriminant ensembles).

## Notation: finalized principles vs provisional settings

| Class | Meaning |
| --- | --- |
| **Finalized principle** | Binding methodological rule for confirmatory design. May not be silently altered. |
| **Provisional numerical setting** | Planning value subject to pilot / validation lock before confirmatory test access. Must be frozen in a tagged commit before the test partition is opened. |

---

## Conditions A–D (retained)

| Condition | Definition |
| --- | --- |
| **A** | Baseline: unmodified representation, natural routing. |
| **B** | Representation intervention: amplify or suppress the target representation; allow natural routing. |
| **C** | Route freezing: same representation intervention as B; clamp specified subsequent routes to baseline (A) assignments. |
| **D** | Route replay: no direct representation intervention; replay altered routing assignments obtained from B. |

**Finalized principle:** Use single-shot interventions for primary feedback experiments. Keep the original input encoding identical across primary causal conditions A–D. Do not repeatedly inject the representation and interpret forced persistence as natural feedback.

---

## F1 — Routing specificity

### Finalized principles

1. Distinguish **generic causal routing sensitivity** from **affect-specific routing effects**.
2. Affect-specific claims require evidence **beyond** matched perturbation magnitude.
3. Required comparison ensembles / directions:
   - Isotropic random directions.
   - Random directions sampled using the **empirical activation covariance** estimated **exclusively from discovery data** at the intervention site.
   - Non-affective semantic directions.
   - Discriminant affective directions.
4. **Primary scaling:** equal L2 perturbation norm at the intervention site.
5. **Secondary scaling:** each concept’s natural projection standard deviation.
6. Measure natural variation at the **same layer, token-selection policy, and recurrent iteration** as the intervention.
7. Apply the validation-derived natural-range bound to **whole strength levels**, not individual treatment outcomes. Preserve paired positive and negative comparisons. Freeze the allowable violation rate before confirmatory testing.
8. Do **not** select intervention directions or settings using test results.
9. **Primary routing metric:** total variation distance (TVD) between baseline and intervention expert-weight distributions, including zero weights for unselected experts.
10. **Secondary routing metrics:** expert identities, assignment flips, logits, and selection margins.
11. **Natural correspondence (required for affect-specific claims):**
    - Estimate natural routing contrasts between affect categories using topic-matched observations.
    - Compare the signed intervention-induced expert-weight shift with the relevant natural routing contrast.
    - Compare random and discriminant interventions against the same target contrast.
    - Evaluate held-out topic generalization.
12. Router-alignment-matched controls remain a **secondary geometric analysis** (not the primary null).

### Provisional numerical settings

| Setting | Provisional value | Lock before confirmatory? |
| --- | --- | --- |
| Intervention strength grid | ±0.5, ±1, ±2 natural SDs, plus zero | Yes (validation) |
| Natural-range bound | 1st–99th percentile projection range on validation | Yes |
| Allowable out-of-range rate per strength level | Freeze before confirmatory testing (value TBD on validation) | Yes |
| Random draws per ensemble (planning) | 32 | Initial planning target |
| H1-only sweep ensemble size | Consider 100 after pilot benchmarking | Recommended; lock after pilot |
| Token positions (primary) | **Last story token** (IPR-03-R1 F-N2 lock) | Locked in `execution_records/ipr_03_r1/fn2_lock.json`; all-token requires prior ≥3-position report |
| Token positions (secondary) | Single position | Confirm in T006/T013 |

**Finalized principle:** Do not claim reliable per-prompt tail percentiles from 32 draws.

### H1 decision rule (finalized principle)

H1 support for an affect direction requires that, at matched natural-range strengths under the primary scaling scheme:

1. **Magnitude superiority (IPR-01-F-N2 / IPR-03-F3):** the affect-induced routing change (primary: per-prompt window TVD, topic-aggregated) exceeds the **isotropic**, **covariance-shaped (discovery-only)**, **non-affective semantic**, and **lexical-control (≥32)** ensembles under the locked control-relative criterion, with controls matched on **realized** δ; **and**
2. **Discriminant / pattern specificity (IPR-01-F-N2 / IPR-03-F3):** natural correspondence uses **baseline-centered signed expert-weight shift vectors** (25 experts × layers 8–10) at iteration t+1; the T012 uncentered-cosine criterion is **retired** and is not evidence; **and**
3. Natural routing contrasts used for correspondence are measured at the **same router window, iteration, and token-selection policy** as the intervention (finalize operational match before **T013**).

If the affect effect lies within a pre-set equivalence bound of the matched random-direction null at every strength in the natural range, H1 is **contradicted** (or **inconclusive** if intervals span both the equivalence bound and the minimum meaningful effect). Exact equivalence bounds and multiplicity handling are locked after the scientific pilot (see Statistical safeguards).

**F-N2 lock (IPR-03-R1):** hash-bound recipe at `execution_records/ipr_03_r1/fn2_lock.json` (AC3.1–AC3.6). T013 analysis must load this lock by hash; CI fails if missing or altered. Pilot settings remain separate from confirmatory locks; sealed-test results are never used for selection.

---

## F2 — Recurrent state and input reinjection

### Finalized principles

1. **Primary intervention site:** carried state at the **end of the recurrent core**, before the next iteration’s input injection.
2. For Huginn, the reported site is the output of **layer 19** under zero-based indexing. **Exact mapping verified in T006** (end of recurrent core; `loop_end_layer - 1`).
3. Select the intervention iteration using **validation data**, requiring **at least two subsequent iterations**.
4. Use **single-shot** interventions.
5. Keep original input encoding identical across primary causal conditions.
6. **Primary routing measurement window:** early recurrent-core layers of the **immediately following** iteration — confirmed as physical layers **8–10**.
7. Record, at minimum:
   - Carried state before injection.
   - Diagonal state-retention factor.
   - Injected input contribution.
   - State after injection.
   - Subsequent router decisions and state trajectories.
8. **Injection retention diagnostic:** ‖Dδ‖ / ‖δ‖, where D is the architectural decay operator.
9. Do **not** interpret this linear diagnostic as a prediction of the complete nonlinear trajectory.

### Measured implementation sensitivity (Path-C; T006 governance)

Scientific causal work uses the locked Path-C numerical policy (BF16, kernel-param-dtype RMSNorm, exclusive SDPA FLASH, B=1 / row 0). Recorded sensitivities that must not be conflated:

| Sensitivity | Status | Implication |
| --- | --- | --- |
| Within-policy numerical variability | Characterized under Path-C differential / R4 | Benign floor for routing comparisons under locked B=1 |
| Batch-geometry sensitivity (ITR-01-F6) | **Major**; distinct from within-policy noise | No batched intervention data until T008 flip-floor |
| Stock xLLM CUDA kernel equivalence | **Not established**; **not blocking** | Bounded fidelity claim; do not assert universal kernel identity |
| Prefix-cache optimization | Blanket flag **disabled**; T006 exact H1/H2 configs may use cache only via validated-config gate | Restricted until T008 expanded equivalence |

Architectural reachability of cross-iteration routers (layers 8–19, iterations ≥1) is **not** demonstrated causal influence; interventions remain later tasks.
10. **Input-dependence diagnostics:**
    - Estimate the affect direction in the actual **injected-input contribution** space.
    - Replace the target projection with its **neutral-discovery mean**.
    - Compare against **norm-matched random ablations**.
    - Measure distribution shift via next-token KL and loss.
    - Check residual affect decodability.
    - Consider LEACE only if simple projection removal is inadequate.
11. Interpret **repeated input ablation** as a **bottom-up dependence diagnostic**, not spontaneous feedback.
12. Keep the matched input-injection / no-injection checkpoint comparison as a **later replication option** (Phase 5), not a primary Phase 4 requirement.

### Provisional numerical settings

| Setting | Provisional value | Lock / verify |
| --- | --- | --- |
| Huginn intervention layer | 19 (zero-based), end of recurrent core | **Verified in T006** |
| Primary routing measurement window | Physical layers 8–10 of the next iteration | **Verified in T006** |
| Intervention iteration *t* | Chosen on validation; ≥2 iterations remaining | Lock on validation |

---

## F3 — Controlled causal contrasts

### Finalized principles

#### Estimands

| Estimand | Definition | Interpretation |
| --- | --- | --- |
| **B−A** | Total intervention effect | |
| **C−A** | Controlled direct-effect contrast | |
| **B−C** | Routing-mediated intervention contrast | |
| **D−A** | Routing replay contrast | |
| **(B−C)−(D−A)** | Interaction contrast | |

These are **controlled intervention estimands**, not automatically natural causal mediation estimates.

#### H2 rule

H2 requires meaningful evidence from **both** B−C and D−A, relative to matched control interventions. Replay effects must reproduce **relevant aspects** of the original downstream change, not merely produce arbitrary divergence.

**Open before T016 and the T017 lock (IPR-01-F-N3):** define operational replay-fidelity metrics (e.g. projection or correlation of D−A onto B−A for state and readout, compared against matched controls). Also state the H3 readout orientation (positive toward the target affect) and the meaning of +k (amplification) explicitly in the confirmatory lock.

#### Outcomes

| Role | Outcome |
| --- | --- |
| Primary (H2) | State divergence at the end of the measurement window |
| Primary (H2) | Next-token distribution KL at the output |
| Primary (H3) | Signed representation readout trajectories |

#### Clamp modes

- **Primary:** clamp expert indices and weights together.
- **Secondary:** indices only.

#### Coverage and consistency

- Record the proportion of intervention-induced routing-weight change covered by the clamp window.
- **Provisional coverage threshold: 80%.** Inadequate coverage requires a wider validated window or appropriately restricted conclusions.
- Require recomputation of `tokens_per_expert` after clamping or replay.
- Use **difference-scale** estimands as primary. Report mediated ratios only when denominators are sufficiently separated from zero.
- Require baseline **clamp-to-self** and **replay-to-self** identity checks.
- **Mandatory positive control:** known router-logit intervention. Demonstrate that the mediation and replay pipeline detects the deliberately induced effect **before** interpreting scientific null results.

### Provisional numerical settings

| Setting | Provisional value |
| --- | --- |
| Clamp-window coverage threshold | 80% |
| Exact clamp window (layers / iterations) | Open until T006 architecture map; primary scope = early recurrent-core routers after intervention in the following iteration |
| Positive-control expert set / bias magnitude | Specify and lock on validation before confirmatory testing |

---

## F4 — Falsifiability and feedback direction

### Finalized principles

1. Use an **independently fitted** representation probe, trained on **discovery data**, **distinct** from the intervention-direction estimation procedure.
2. Let **M(k) = B(k) − C(k)** on the independent target representation readout.
3. **Odd component:** [M(+k) − M(−k)] / 2.
4. **Even component:** [M(+k) + M(−k)] / 2.
5. Interpret the **odd** component only for directional feedback, under the convention that the independent readout is oriented **positive toward the target affect** and that **+k means amplification** of that affect (IPR-01-F-N3; state explicitly in the T017 lock):
   - **Positive:** routing-mediated reinforcement.
   - **Negative:** routing-mediated suppression.
   - **Practically equivalent to zero:** evidence against meaningful directional feedback within tested conditions.
6. The **even** component is a sign-independent bias. Do **not** classify it as reinforcement or suppression.
7. Compare affect interventions with matched control interventions measured using the **same** target readout.
8. **Primary test order:** two-sided test of meaningful control-relative feedback, then directional classification.
9. **Stabilization** is a **separate secondary hypothesis:** reduced iteration-to-iteration volatility while preserving representation magnitude relative to baseline and matched controls. Define its window and thresholds **before** confirmatory testing.
10. Use equivalence testing. Distinguish **supported**, **contradicted**, and **inconclusive**.
11. Do **not** interpret a nonsignificant result alone as evidence of absence.
12. Representation-validation failure remains a **feasibility limitation**, not a falsification of the mechanism.

### Provisional numerical settings

| Setting | Provisional value | Lock |
| --- | --- | --- |
| Equivalence bounds | 0.1–0.2 natural readout SD | Finalize using validation data and scientific justification before opening the test partition |
| Stabilization window / volatility thresholds | TBD | Define before confirmatory testing |
| Secondary α for stabilization | TBD | Lock with multiplicity plan |

---

## Statistical safeguards (finalized principles)

- Use paired comparisons.
- Account for prompt, topic, and scenario-family dependence.
- Do not treat tokens or random directions as independent prompts.
- Record random seeds and Monte Carlo uncertainty.
- Prespecify primary endpoints and multiplicity handling.
- Lock confirmatory settings in a **tagged commit** before test access.
- **T005-P-R1 / T005-M:** `routerinterp.models.power_sim` runs are **preliminary effect-threshold simulations**, not complete inferential power estimates. Calibrated statistical tests and null simulations are required before T017. Do not report current sims as confirmatory power.
- **Test cell (sealed design, not accessed here):** 20 topics × 7 categories × **2** stories/cell = 280 narratives. Inference clusters at the **topic** level (N=20), not story level. Do not expand/repartition without approval.

## Efficiency gates (T005-P-R1; do not weaken identification)

- Prefix-cached continuations and intervention batching may be used for H1/H2/H3 **only after** numerical and routing equivalence to full B=1 forwards (`docs/MINIMAL_PYTORCH_RUNTIME.md` §3.1–3.2).
- Inadequate equivalence → retain full forwards; descope ensembles/strengths rather than weakening B−C/D−A or controls.

---

## Associated instrumentation and analysis requirements

These requirements bind later tasks when authorized. This document does **not** authorize those tasks.

### T006 — Architecture mapping

- Verify Huginn end-of-core intervention site (reported layer 19) and recurrent-core layer index mapping.
- List routers that can receive cross-iteration input.
- Confirm provisional “first three recurrent-core layers” measurement window or revise with written justification.
- Record injection operator parameters needed for ‖Dδ‖/‖δ‖.

### T007 — Instrumentation

**Implemented** locally (`docs/INSTRUMENTATION.md`; `src/routerinterp/instrumentation/`).

- Record carried state before/after injection, diagonal retention factors, injected contribution, router decisions, and state trajectories.
- Implement clamp/replay hooks that recompute `tokens_per_expert`.
- Support primary (indices+weights) and secondary (indices-only) clamp modes.
- Record window coverage of intervention-induced routing-weight change.
- Support identity checks (clamp-to-self, replay-to-self).
- Verify injection equation against captured post-injection states; archive full diagonal `D`.
- Restrict prefix-cache adoption to T006-validated configurations until T008.
- Prepare (do not execute) the predetermined engineering positive control for T008.

### T008 — Instrumentation validation

- Validate hooked vs unhooked forward equality under the inference path.
- Implement and demonstrate a predetermined **engineering** router-logit positive control through B−C and D−A detection. The engineering intervention is **independent of the later scientific dataset** and must not wait on T009 data preparation. Scientific calibration of related magnitudes or expert sets may occur in subsequent authorized tasks and does not replace the T008 engineering demonstration.
- Measure flip floor under the intended precision policy (later Phase 2 detail).

### T011 — Representation validation

- Fit the independent readout probe on discovery data only, with a method distinct from intervention-direction estimation.
- Support natural-range projection statistics at the intervention site/iteration/token policy.
- Enforce the end-of-recurrent-core held-out-topic **decodability feasibility gate** (IPR-01-F9 representation portion).
- Require lexical, stylistic, topic, VAD, and discriminant-specificity controls. Calmness is the same-quadrant discriminant for primary relaxation.
- Train and evaluate the discovery-only lexical (BoW/TF-IDF) baseline; residualize affective projections on lexical features and discovery-only NRC VAD covariates as specified in `data/DATASET_SPEC.md` and `docs/T009_VAD_WORD_LEVEL.md`.
- Do not use test data to select directions or strengths.

### T012 — Router visibility

- Support secondary router-alignment / geometric analyses without making them the primary H1 null.
- Support natural routing-contrast estimation on topic-matched observations.

### T013 — Activation interventions

- Implement single-shot end-of-core interventions with primary L2 and secondary natural-SD scaling.
- Sample isotropic and covariance-shaped random ensembles (planning: 32; consider 100 for H1-only sweep after pilot).
- Apply strength grid and whole-level natural-range bound.
- Compute primary TVD and secondary routing metrics.
- Evaluate natural correspondence and held-out topic generalization without test-based selection.

### T014 — Cross-loop routing effects

- Measure routing in the primary next-iteration early-core window.
- Track signed readout trajectories for H3 across subsequent iterations.

### T015 — Route freezing

- Implement condition C with primary/secondary clamp modes.
- Enforce coverage reporting and restricted conclusions if coverage is inadequate.
- Support input-contribution mean-replacement ablation diagnostics (bottom-up dependence).

### T016 — Route replay

- Implement condition D with `tokens_per_expert` recomputation.
- Require replay-to-self identity checks.
- Assess whether replay reproduces relevant aspects of B’s downstream change.

### T017 — Pilot analysis and go/no-go

- Estimate variance; leave final power to the scientific pilot.
- Lock confirmatory endpoints, equivalence bounds, multiplicity, ensemble sizes, and windows in a tagged commit before test access.
- Apply H1/H2/H3 decision rules with control-relative criteria and odd/even decomposition.
- Do not clear go/no-go solely on generic perturbation magnitude.

---

## Explicitly out of scope for this document

- F5 / F7 / F8 dataset and construct amendments (documented in `data/DATASET_SPEC.md` under IPR-01-R2; not duplicated here except where instrumentation tasks bind).
- F6 model strategy and compute-policy amendments (documented under IPR-01-R3 in `docs/MODEL_SPEC.md` / `docs/COMPUTE_FEASIBILITY.md`).
- Implementation of T005–T017.
- Experiments, model downloads, dataset preparation, annotation execution, Modal execution.
- Gate clearance.

---

## Runtime fidelity bound (ITR-01-R3)

**Finalized principle:** Causal experiments on this runtime claim fidelity only to the locked numerical policy (path C; BF16; B=1 / row 0; FA2-class SDPA flash). Exact equivalence to stock xLLM CUDA kernels has **not** been established.

**Finalized principle:** Distinguish **batch-geometry sensitivity** from numerical variability within the locked policy. Do not treat a universal 6% minimum detectable effect as a scientific floor.

**Finalized principle:** Do not enable intervention batching for confirmatory work until equivalence to the locked B=1 runtime is validated and recorded. Prefix-cache remains blanket-disabled; only T006-validated `(kind, completed_recurrences, seq_len)` tuples may use cache pending T008 expanded equivalence.

**T009-A / IPR-02 documentation:** Route-mediated effects refer to **recurrent-core routing**. The deterministic repeated-forward numerical floor is an instrumentation bound, **not** a scientific null distribution. P2-F1 and P2-F2 are mandatory gates before scientific intervention execution (`docs/SCIENTIFIC_INTERVENTION_GATES.md`). Path C and B=1 remain locked.

