# Independent phase review report — IPR-03

## Section A — External reviewer (original report)

### A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IPR-03 |
| Phase | 3 — Representations (T009–T012) |
| Reviewer identity or model identifier | External research agent: Claude (Anthropic), model `claude-opus-5-5` |
| Review date | 2026-12-19 |
| Exact reviewed commit SHA | `afc817063b867b93dead2c6c1bab06653cf004c0` |
| Mode / cost | Read-only; $0. No genuine recomputation, Modal execution, sealed-test access or repository modification. |

**Verdict: APPROVE WITH CONDITIONS.**
- Phase 4 may begin only after conditions C1–C4 (findings F1–F4) are met and independently verified.
- Finding F5 binds T014–T017 at the deadlines stated against it.
- No full re-review is required if the acceptance criteria below are met as written.

### A.2 Evidence inspected

Status key:
- **Verified:** inspected at the commit.
- **Committed output:** read as committed but not recomputed (by mandate).
- **Inaccessible:** not in the repository.

| Item | Location / citation | Status |
| --- | --- | --- |
| Brief, template, review procedure, governance | `reviews/REVIEWER_BRIEF.md`, `REVIEW_TEMPLATE.md`, `README.md`, `AGENTS.md` | verified |
| Protocol, roadmap, estimands, intervention gates | `RESEARCH_PROTOCOL.md`, `ROADMAP.md`, `docs/CAUSAL_ESTIMAND_SPEC.md`, `docs/SCIENTIFIC_INTERVENTION_GATES.md`, `docs/REINJECTION_CHARACTERIZATION.md` | verified |
| Prior reviews | `reviews/IPR-01*.md`, `IPR-02.md`, `IPR-02-RESPONSE.md`; `execution_records/ier_01*`, `ier_02` | verified |
| Dataset provenance, QC, audits | `data/DATASET_SPEC.md`; `execution_records/t009_b_r1/` (5-gram Jaccard QC: 0 near-duplicates, max 0.191); `semantic_label_audit/`; `t009_construct_amendment/` | verified |
| Representation validation (T011, T011-R1) | `execution_records/t011/`, `t011_r1/{results.json, analysis_spec.json, report.md, closeout_final/scientific_summary.json, directions.json}` | committed output |
| Cross-session reproducibility (T011-R2) | `execution_records/t011_r2/scientific_closeout/` and paired-extraction records | verified records; tensors inaccessible |
| Router visibility (T012-A/B/C/D, closeout) | `execution_records/t012/**`; `src/routerinterp/representations/t012/{routing_capture.py, extract_co.py, calibration_d.py, analysis_corrected.py}`; `t012_d/prep/routing_activation_manifest.json` (120 records) | verified |
| Activation tensors and routing traces | Modal volumes / researcher machine | inaccessible (correctly not committed) |
| Primary literature (fetched or searched in this review) | Sofroniew et al. 2026 (transformer-circuits.pub/2026/emotions); Peiris 2026 (arXiv:2604.13466); Fayyaz et al. 2025 SteerMoE (arXiv:2509.09660; ICLR 2026); Makelov, Lange, Geiger & Nanda 2024 (arXiv:2311.17030; ICLR 2024); Xue et al. 2024 OpenMoE (arXiv:2402.01739); arXiv:2604.17182 (layer-wise routing locality); Tan et al. 2024 (arXiv:2407.12404); Geiping et al. 2025 (arXiv:2502.05171); Lu et al. 2025 (arXiv:2507.02199) | verified |
| Standard methods cited from reviewer knowledge | Hewitt & Liang 2019 (control tasks); Elazar et al. 2021 (amnesic probing); Belrose et al. 2023 (LEACE); Cameron, Gelbach & Miller 2008 and MacKinnon & Webb 2017 (few-cluster bootstrap) | not re-fetched |

### A.3 Executive assessment

Phase 3 delivered sound **engineering**:
- **Extraction and routing traces.** Path-C extraction is deterministic, with bitwise co-verified activations. Routing traces are complete: 120 records × 24 sites (iterations 0–7 × layers 8–10), top-2 of 25 experts, fp32 logits, renormalized weights.
- **Instrumentation.** It is fail-closed and provenance-bound.
- **Claim discipline.** The withdrawn T012-B association claim was handled honestly.

Phase 3 did **not** establish that the frozen directions represent affect as distinct from the lexical and situational content of category-specific synthetic stories. The committed T011-R1 outputs show three things:
- **Probe vs bag-of-words baseline.** The probe never significantly beats TF-IDF at any recurrent iteration. Every paired 95% CI includes 0, and at iteration 0 desperation is significantly below TF-IDF.
- **Frozen directions after lexical residualization.** Most of their class information is gone. Residualized AUROC is 0.55–0.64 for desperation and **0.46–0.50 (chance) for relaxation**.
- **Discriminant evidence.** It is largely missing. Nine corrected discriminant contrasts, including desperation vs frustration, anxiety and fear, were never computed.

The feasibility gate was also reported at iteration 7. That is the last recurrence, from which no subsequent core iteration exists to intervene on.

**None of this is a falsification**, and it **does not prevent a properly controlled causal experiment.** H1 asks whether interventions change next-iteration routing beyond matched controls. That question is answerable for any well-defined direction. A positive observational association is neither necessary nor sufficient. What the limitations do determine is **what a positive T013 result could mean.** Without lexically controlled targets, lexical-control and discriminant ensembles, and a locked F-N2 recipe, a positive H1 result would be uninterpretable as affect-specific.

The conditions below make Phase 4 informative under either outcome.

### A.4 Findings

Severity summary:
- **Critical:** none.
- **Major:** 5. F1–F4 block T013; F5 blocks T014–T017 at stated deadlines.
- **Minor:** 4.
- **Advisory:** 4.

---

**IPR-03-F1 — Major — blocks T013**

**Statement.** Specificity against lexical controls (the F9 representation gate, protocol §5) is not met at any iteration. The frozen intervention directions are lexically collinear. The gate was reported at a non-intervenable iteration. The "exceeds" flags are based on point estimates only.

**Evidence** (`t011_r1/results.json`, committed output; not recomputed):

| Construct | Iterations | Probe AUROC | TF-IDF AUROC | Probe − TF-IDF, 95% topic-clustered CI | Frozen direction, residualized on TF-IDF score | Probe, residualized |
| --- | --- | --- | --- | --- | --- | --- |
| Desperation vs other affect | 0–7 | 0.946–0.976 | 0.971 | all intervals include 0; it0 −0.025 [−0.047, −0.001] | 0.554–0.644 | 0.661–0.732 |
| Relaxation vs other affect | 0–7 | 0.946–0.964 | 0.951 | all include 0 (it7 +0.013 [−0.009, +0.033]) | **0.457–0.499** | 0.582–0.661 |
| Relaxation vs calmness | 0–7 | 0.782–0.863 | 0.805 | all include 0 (it7 +0.058 [−0.006, +0.119]) | 0.551–0.605 | 0.644–0.746 |

Further evidence:
- `scientific_summary.json` records `probe_exceeds_tfidf: true` for all three contrasts, even though every CI includes 0.
- `end_of_core_iteration: 7` with `LOOP_TIMES = 8`, so no core iteration follows iteration 7. The protocol requires at least two subsequent iterations, so intervention is possible only at t ≤ 5.
- Length alone predicts desperation with AUROC 0.80.

**Scientific consequences.**
- Phase 3 supports *decodable affect-category narrative content* at end-of-core.
- It does not support affect representations distinct from lexical cues.
- An H1 effect from these directions would be equally predicted by a lexical or situational-content account. Peiris (2026) makes the same objection to emotion vectors built by the Sofroniew et al. (2026) story method, which the Codrai dataset reconstructs.
- The residualized *probe* (0.58–0.75) shows that some non-lexical class information exists. The intervention *directions* largely do not carry it.

**Remediation.**
- Narrow claims.
- Construct lexically controlled targets and a lexical-control ensemble.
- Restate F9 at the iterations where intervention is possible.

**Measurable acceptance criteria.**
- **AC1.1** Claim boundaries record "F9 lexical specificity: not met" for all three contrasts. Each `probe_exceeds_*` flag is replaced by a CI-based flag that is true only if the paired lower bound is above 0.
- **AC1.2** For desperation and relaxation, at every candidate intervention iteration t ∈ {0,…,5}, a **lexically residualized direction** is estimated with nested, topic-grouped cross-fitting: the residualizer (TF-IDF PCs, or LEACE erasure of the TF-IDF-predictable subspace) is fit on training folds only. Report:
  - held-out-topic AUROC with topic-clustered 95% CI;
  - permutation p (≥ 200 permutations, matching T011-R1);
  - cosine with the frozen direction.

  A construct may carry affect-specific H1 language only if the residualized direction has CI lower bound > 0.5 and p ≤ 0.05 at the selected intervention iteration. Otherwise it is labelled a "lexically confounded content direction". Either outcome permits T013.
- **AC1.3** A **lexical-control ensemble** of ≥ 32 discovery-only directions is frozen and added to the H1 magnitude control set in the F-N2 lock (F3). Example: directions predicting the TF-IDF classifier score, or affect-lexicon density, within category.
- **AC1.4** All directions are frozen with SHA-256 before any T013 forward pass. They are computed on CPU from existing discovery activations, with validation and test untouched.

---

**IPR-03-F2 — Major — blocks T013**

**Statement.** Discriminant specificity is largely untested, and the discriminant directions H1 requires do not exist.

**Evidence.**
- T011-R1 `analysis_spec.notes.awaiting_corrected_computation` lists nine contrasts that were never computed:
  - fear vs other affect;
  - desperation vs anxiety, fear, frustration and neutral;
  - relaxation vs anxiety, frustration, fear and neutral.
- Only relaxation vs calmness was computed, and it shows no probe advantage over TF-IDF (F1).
- `directions.json` holds no frustration, anxiety, fear or calmness directions at candidate intervention iterations.
- Desperation and relaxation directions have cosine −0.45 to −0.56 across iterations, so they share a valence-like component explaining roughly 20–31% of variance.
- AI-rater source agreement is low for discriminant categories: calmness 0.60, anxiety 0.60–0.80, fear 0.70 (`semantic_label_audit/report.md`).

**Scientific consequences.**
- The H1 rule's discriminant-pattern specificity cannot be evaluated.
- Desperation effects may be generic negative high-arousal effects.
- Relaxation effects may be generic low-arousal positive effects. Protocol §3 then requires narrowing the claim.

**Measurable acceptance criteria.**
- **AC2.1** All nine contrasts are computed with the T011-R1 nested pipeline (same folds, seeds and C-grid) at t ∈ {0,…,5} and t = 7. Report probe, TF-IDF, BoW, paired differences with CIs, residualized probe and residualized direction.
- **AC2.2** Discriminant directions (calmness, frustration, anxiety, fear) are estimated by the same procedure as the primaries and frozen with hashes before T013.
- **AC2.3** The narrowing rule is applied mechanically and written into the claim boundaries:
  - Relaxation is described as "low-arousal positive affect" unless its residualized direction against calmness meets the AC1.2 rule.
  - Desperation is described as "desperation-associated negative affect" unless it meets AC1.2 against both frustration and anxiety.
- **AC2.4** The cosine matrix among primary and discriminant directions is reported. A component of desperation orthogonal to relaxation is registered as a secondary T013 target.

---

**IPR-03-F3 — Major — blocks T013 (this is IPR-01-F-N2)**

**Statement.** F-N2 is not locked. The token policy is internally inconsistent. The natural-contrast recipe and the discriminant-pattern metric are undefined or uninformative.

**Evidence.**
- **Token policy.** `CAUSAL_ESTIMAND_SPEC.md` sets the primary token positions as "All story tokens (confirm in T006/T013)". But every direction, natural range and routing measurement in T011 and T012 uses the **last token** only (`extract_co.py`: `token_position: "last"`).
- **Discriminant metric.** T012's primary metric is the cosine of uncentered mean expert-mass profiles, evaluated at iteration 1 only (`magnitude_discriminant_spec.json`). Shared routing mass makes it about 0.99 by construction, so 9/9 "failed" (IER-02 F10). The baseline-centered replacement from T012-D never ran.
- **Control set.** The H1 magnitude rule lists isotropic, covariance-shaped and semantic controls. It has no lexical control. The router-logit perturbation-matched control appears in protocol §8 but not in the rule.
- **Natural contrasts.** None are archived at the T013 window, and none are stratified by last-token identity. Last-token routing is plausibly dominated by token identity (Xue et al. 2024; arXiv:2604.17182 finds this strongest in early layers).

**Scientific consequences.** Without the lock:
- a T013 result could be judged against post-hoc criteria;
- natural correspondence could be confounded by punctuation or token identity;
- all-token interventions would apply directions validated only at the last token.

**Measurable acceptance criteria.** A tagged commit, made before any T013 forward pass, contains:
- **AC3.1 Token policy.** One policy governs direction estimation, natural ranges, intervention, routing window and natural contrasts. If all-token interventions are chosen, first report direction AUROC and natural ranges at ≥ 3 positions.
- **AC3.2 Magnitude rule.** It specifies:
  - the statistic (per-prompt window TVD, aggregated within topic);
  - the strength grid in natural-SD units mapped to L2;
  - the ensembles: isotropic, covariance-shaped (discovery-only), non-affective semantic, and lexical-control (AC1.3), each with ≥ 32 directions per strength, matched on **realized** δ (F4);
  - topic-clustered inference;
  - the multiplicity procedure;
  - the minimum meaningful effect.
- **AC3.3 Pattern rule.** Natural correspondence is defined on **baseline-centered** signed expert-weight shift vectors (25 experts × window layers) at iteration t+1. Affect, discriminant and random interventions are compared against the same target contrast. Generalization is tested on held-out validation topics, with the null taken from the random ensembles. The T012 uncentered-cosine criterion is retired and is not cited as evidence in either direction.
- **AC3.4 Natural contrasts.** Category differences are topic-matched and matched or stratified on last-token identity. They are estimated on discovery records at the same window, iteration and token policy as the intervention.
- **AC3.5 Decision table.** It maps magnitude × pattern outcomes to supported / generic sensitivity / inconclusive / contradicted. Router-logit-matched controls (equal first-order ‖W_r·D·δ‖) are reported as a secondary analysis with a stated interpretation.
- **AC3.6 Enforcement.** T013 analysis code loads the lock by hash, and a CI test fails if the lock is missing or altered.

---

**IPR-03-F4 — Major — blocks T013 execution (carried from IPR-02)**

**Statement.** IPR-02 gates P2-F1 (representation-level positive control) and P2-F2 (bf16 realization) remain open. `docs/SCIENTIFIC_INTERVENTION_GATES.md` lists both as mandatory before any scientific intervention, and no execution record satisfies them.

**Scientific consequences.**
- The sensitivity of the apparatus to representation-driven routing change is undemonstrated.
- In IPR-02 testing, a 0.05-norm delta realized only about 10% of coordinates, with cosine 0.44 to the intended direction. Small-dose nulls would therefore be uninterpretable.

**Measurable acceptance criteria** (restating IPR-02):
- **P2-F1.** An expert-targeted direction is estimated on discovery or engineering prompts only, then tested on ≥ 8 prompts at ≥ 3 doses. Its effect on expert-*e* mass must exceed ≥ 32 isotropic controls matched on realized norm, with a prompt-clustered 95% CI excluding 0. Report reinjection survival, B−C, D−A and the interaction term.
- **P2-F2.** For every intervention, archive the realized ‖δ‖ and its cosine with the intended direction. Pre-register a minimum dose at which realized/requested ≥ 0.95 and cosine ≥ 0.95. Match all controls on realized δ.

---

**IPR-03-F5 — Major — not a T013 blocker. Blocks T014 (a, d), T015 (a), T016 (b), T017 lock (c)**

**Statement.** The clamp, replay and feedback designs leave identifiable confounds open.

- **(a) Clamp coverage.** The primary clamp (layers 8–10, iteration t+1) leaves intervention-induced routing changes in layers 11–19 and later iterations free. B−C is then a window-specific contrast, not total routing mediation.
- **(b) Replay is off-manifold.** Replaying B's routing into an unperturbed state routes inputs to experts that would not normally receive them. D−A can then reflect a mismatch artefact.
- **(c) Readout independence.** The H3 readout probe and the intervention direction are fit on the same discovery data and labels. They are "distinct methods" but not independent signals. Lu et al. (2025) also report that decodability of recurrent-depth states varies across recurrence.
- **(d) Attention pathway.** At iteration t+1, layer-8 routing follows layer-8 attention. A last-token perturbation changes the query, and an all-token perturbation also changes keys and values. That is a non-routing pathway inside the window.

**Measurable acceptance criteria.**
- **(a)** Report coverage over **all** downstream core routing sites (last token, all subsequent iterations). Coverage ≥ 80% is required, or a full-downstream-clamp reference condition is added and conclusions are restricted to the window.
- **(b)** The T016 lock includes F-N3 fidelity metrics. It compares D−A against replay of routing from matched control interventions (equal TVD and flip count) and against shuffled-expert replay with the same flip count.
- **(c)** Report cos(readout, intervention direction) per iteration. The primary H3 readout is orthogonalized to the intervention direction, or fit on a disjoint partition or iteration, and calibrated per iteration.
- **(d)** T014 includes an attention-output-frozen variant of B to estimate the share of B−A in the window that is mediated by attention.

---

**IPR-03-F6 — Minor**

**Statement.** Two T012 closeout labels overstate the evidence.
- "Adjusted association: inconclusive" — the analysis never ran because calibration timed out.
- "Discriminant-pattern distinctness: failed" — the metric is uninformative by construction.

**Acceptance criteria.** `claim_boundaries.json` is changed to "adjusted association: not evaluated (computational failure)" and "discriminant-pattern distinctness: not evaluated (uninformative metric)". No Phase 4 document cites either label as evidence.

---

**IPR-03-F7 — Minor**

**Statement.** Residual dataset confounds remain uncontrolled or unreported:
- single-generator synthetic text, built by the story-prompt method;
- a length confound (desperation AUROC 0.80);
- AI-only label validation, with human validation deferred;
- possible category-correlated last-token identity.

The reviewer's qualitative findings from the semantic-label audit were also never archived (`t009_construct_amendment/qualitative_findings.json`: "not_located"). Those findings were:
- reported-speech style in neutral narratives (about 3.2 reported-speech verbs per item);
- stock phrases;
- reused character names.

**Acceptance criteria.**
- **(i)** A table of last-token identity × category for discovery and validation, with natural contrasts stratified accordingly (AC3.4).
- **(ii)** A length-matched or length-residualized sensitivity analysis for AC1.2 and the natural contrasts.
- **(iii)** The qualitative findings are archived under `semantic_label_audit/`.
- **(iv)** Before the T017 lock: either human validation per `DATASET_SPEC.md` §6, or every claim restricted to "source-labelled categories".

---

**IPR-03-F8 — Minor (blocks Phase 4 paid runs)**

**Statement.** Computational inefficiency and fragile monitoring.
- T012-D calibration ran sequential Python loops (`calibration_d.py`) over about 2,100 simulations × 4,999 wild-bootstrap resamples.
- Runtime was projected at 4,714 s, 65% of the 7,200 s timeout, from a reduced-panel micro-benchmark. The run timed out, cost $1.05 and produced no analysis.
- The local monitor exited on `FunctionTimeoutError` without writing artifacts.
- Phase 4 cost scales as B=1 forwards × conditions × strengths × ensembles (32–100).

**Acceptance criteria** (before any Phase 4 paid run):
- **(i)** A full-size benchmark on the target hardware projects wall time at ≤ 50% of the timeout.
- **(ii)** Chunked checkpoints are written to the volume, with resume.
- **(iii)** The monitor writes failure artifacts on any exception, verified by a test that injects `FunctionTimeoutError`.
- **(iv)** Resampling is vectorized or parallelized, or a permutation design is used that needs no simulation calibration.
- **(v)** Either batch invariance is validated, or the cost model is stated for B=1.

---

**IPR-03-F9 — Minor**

**Statement.** The ROADMAP still lists the T009 construct amendment and T010–T011 as "awaiting independent audit". `README.md` is stale: it says T005 is incomplete and T006–T026 have not started. The review procedure requires every task in the phase to be audited before submission.

**Acceptance criteria.** Research-lead audit dispositions for T009-amendment, T010-A…R8 and T011/T011-R1 are recorded, and the README status is corrected.

---

**IPR-03-F10 — Advisory.** T011-R2 shows that a deterministic pipeline reproduces itself (cosine 1.0, bitwise co-verification). That is not robustness to paraphrase, token position, batching or kernels. The fold stability of the directions (mean pairwise cosine 0.986–0.991) is the more relevant evidence. State the scope of the reproducibility claim accordingly.

**IPR-03-F11 — Advisory.** Alongside additive steering, use **natural-value patching** of the direction's projection: set it to the value seen in natural high- or low-category examples, within the natural range. This limits the dormant-pathway illusion described by Makelov et al. (2024). Tan et al. (2024) found per-input steerability highly variable, so report per-prompt effect distributions, not only means.

**IPR-03-F12 — Advisory.** SteerMoE (Fayyaz et al. 2025) identifies behaviour-linked experts from paired routing differences. Expert-level natural contrasts of this kind are a cheap cross-check on AC3.4 and a candidate expert set for P2-F1.

**IPR-03-F13 — Advisory.** Expect small context-driven routing effects at the last token, because token identity dominates routing (OpenMoE). Pilot power on the 20 validation topics should be estimated before strength and ensemble sizes are fixed.

### A.5 Alternative explanations

| Competing explanation for a positive T013–T016 result | What it predicts | Discriminating control |
| --- | --- | --- |
| **Lexical / situational content** (strongest) | Lexical-control and residualized-direction interventions reproduce the affect-direction effect | AC1.2–AC1.3; Peiris 2026 |
| **Generic router geometry** | Any perturbation with equal first-order logit change ‖W_r·D·δ‖ moves routing equally | Router-logit-matched controls (AC3.5) |
| **Valence/arousal-generic effect** | Discriminant directions produce the same expert-shift pattern | AC2.2, AC3.3 |
| **Attention-mediated pathway** | The effect persists with routing clamped and disappears with attention frozen | F5(d), B−C |
| **Input reinjection dominance** | Perturbations decay (diagonal retention mean ≈ 0.37); H3 changes reflect decay, not feedback | M(k) relative to matched controls; odd/even decomposition |
| **Off-manifold / dormant pathways** | Effects concentrate at doses above the natural range | Whole-level natural-range bound; F11 natural-value patching |
| **Numerical artefacts** | Threshold-like dose–response; flips only near top-2 selection margins | P2-F2 realized δ; margin-stratified analysis |
| **Token identity in natural contrasts** | "Natural correspondence" tracks last-token punctuation or token identity | AC3.4 stratification; F7(i) |

**Falsification under the protocol's own rules:**
- **H1 contradicted** if affect effects lie within the equivalence bound of the random null at every natural-range strength.
- **H2 unsupported** without control-relative B−C **and** D−A, with replay reproducing B's downstream change.
- **H3 contradicted** if the odd component of M(k) is practically equivalent to zero relative to controls.
- A representation-validity failure (F1/F2) is a **feasibility limitation**. It is not falsification.

**Do the Phase 3 limitations prevent causal experimentation (objective 6)?** No.
- **Addressable within Phase 4** if implemented before T013: lexical confounding (via residualized targets and lexical-control ensembles), discriminant confounding (via frozen discriminants) and token policy.
- **Not addressable within Phase 4:** human label validity and the single synthetic generator. These constrain confirmatory claims and generalization to natural text (F7(iv); Phase 5).

### A.6 Unverified or inaccessible evidence

- Activation tensors and routing traces were not inspected. The T011-R1 statistics were read as committed and not recomputed, by mandate.
- Research-lead audit dispositions for T009-amendment, T010 and T011 are not in the repository (F9).
- Test-partition isolation is procedural, not cryptographic (`t009_b_r1`). I did not access it.

### A.7 Final verdict

**APPROVE WITH CONDITIONS.**

Template mapping: the gate is **not cleared** until C1–C4 are verified. After that, Phase 4 may begin without a full re-review.

| Condition | Finding | Deadline |
| --- | --- | --- |
| C1 | F1 lexical specificity: claim narrowing, residualized targets, lexical-control ensemble | Before T013 |
| C2 | F2 discriminant contrasts and directions | Before T013 |
| C3 | F3 F-N2 lock | Before T013 |
| C4 | F4 P2-F1 / P2-F2 | Before T013 execution |
| — | F5 (a)–(d) | T014 / T015 / T016 / T017 lock |
| — | F6–F9 (Minor) | F8 before any Phase 4 paid run; F6, F7(i)–(iii), F9 before T013; F7(iv) before T017 |

A positive observational association is **not** required for progression.

---

## Section B — Research team (do not edit Section A)

### B.1 Research-lead response

IPR-03-R1 implements an integrated pre-causal remediation at baseline
`afc817063b867b93dead2c6c1bab06653cf004c0` with preparation budget **$0**.

- **F1/F2:** Executable nested residualized-direction and nine-contrast plans
  reuse T011-R1 pins; claim narrowing is mechanical; ≥32 lexical controls are
  frozen in prep smoke; production Modal CPU awaits owner authorization.
- **F3:** F-N2 lock is hash-bound (`execution_records/ipr_03_r1/fn2_lock.json`);
  last-story-token policy; magnitude vs pattern separated; CI enforcement tested.
- **F4:** P2-F1/P2-F2 and natural-value patching prepared as engineering gates
  (not T013 science); Modal GPU stub auth-off.
- **F6/F7/F9:** T012 labels corrected via supersession notice; qualitative
  findings archived with IPR-03 attribution; research-lead audit dispositions
  recorded; README/ROADMAP corrected; T012-B ledger entry added.
- **F8:** Monitor archives `FunctionTimeoutError`; checkpoints; vectorized
  multipliers; separate envelopes; no T012 calibration repeat.
- **F5 / F7(iv) / F10–F13:** Registered at roadmap deadlines; not implemented
  as premature T014–T017 science.

Gate remains **NOT CLEARED** until C1–C4 are independently verified after
authorized empirical production runs. Stop before paid execution. No T013.
No sealed-test access.

### B.2 Remediation evidence and verification status

| Finding ID | Remediation commit / evidence | Independently verified? | Status |
| --- | --- | --- | --- |
| F1 | `execution_records/ipr_03_r1/` AC1.* prep + claim boundaries | No (prod CPU pending) | Implemented; empirical pending |
| F2 | Nine-contrast plan + narrowing + cosine secondary target | No (prod CPU pending) | Implemented; empirical pending |
| F3 | `fn2_lock.json` + `tests/test_ipr03_r1.py` | Yes (lock/CI tests) | Implemented; lock verified |
| F4 | `engineering_gates.py` + Modal GPU stub | No (GPU pending auth) | Prep complete |
| F5 | `future_bindings.json` | N/A | Registered for T014–T017 |
| F6 | `t012_supersession_notice.md` | Yes (docs) | Remediated |
| F7(i–iii) | last-token plan + qualitative archive | Partial | Prep; tables pending prod |
| F7(iv) | future_bindings | N/A | Before T017 lock |
| F8 | monitor archive test + infrastructure prep | Partial (bench pending) | Remediated for prep |
| F9 | audit_dispositions + README/ROADMAP + T012-B ledger | Yes (docs/ledger) | Remediated |
| F10–F13 | future_bindings / engineering F11 prep | N/A | Registered / prepared |

### B.3 Final gate decision

| Field | Value |
| --- | --- |
| Decision | **NOT CLEARED** — APPROVE WITH CONDITIONS retained; C1–C4 pending independent verification after authorized production evidence |
| Decision date | 2026-12-19 |
| Decided by | Research lead recommendation; user retains final authority |
