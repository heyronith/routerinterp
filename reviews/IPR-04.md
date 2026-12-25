# Independent phase review report

## Section A — External reviewer (original report)

### A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IPR-04 |
| Phase | T017: causal evidence, statistical validity, scaling justification |
| Reviewer identity or model identifier | Claude (Anthropic), model `claude-opus-5-5` |
| Review date | 2026-12-25 |
| Exact reviewed commit SHA | `757192b268efcb27b96dabcf5f51b260d2aef567` |

Mode: read-only, $0. No repository changes, no paid computation, no sealed-test access, no new experiments. All re-analysis used the archived raw measurements.

### A.2 Evidence inspected

| Item | Location / citation | Status |
| --- | --- | --- |
| Evidence package, synthesis, go/no-go, protocol, reviewer brief, template | `execution_records/t017/IPR04_EVIDENCE_PACKAGE.md`, `docs/T017_*`, `RESEARCH_PROTOCOL.md`, `reviews/REVIEWER_BRIEF.md`, `reviews/REVIEW_TEMPLATE.md` | verified |
| Raw measurements, 6 invocations × 4 prompts × 50 packs | `execution_records/ipr_03_a/recovery/…gpu_0000–0005/retrieved/*/raw_measurements.json` | verified; all 6 match their hash manifests (36/36 resolvable manifest entries) |
| Registered estimands | `execution_records/t017/registered_estimands.json` | verified; reproduced independently from raw data (max abs diff 3e-13) |
| Analysis and statistics code | `ipr03_a/analysis.py`, `stats.py`, `estimands.py`, `natural.py`, `routing.py`, `replay.py`, `spec.py` | verified |
| Clamp/replay key set | `spec.py` (`CLAMP_ALL_RECURRENT_CORE_LAYERS = True`); 84 override sites per pack (12 core layers × iterations 1–7) | verified |
| Execution commits and code changes | `2214704`, `b80f385`, `a9a4d83`, `fc0db53`; `src/` diffs limited to lifecycle, supervision, continuation and ceiling | verified |
| Failure history | `ipr_03_a/production/` (packaging FAIL, 0 forwards); `recovery/historical_incomplete/` (invocation 0000 only); `failed_continuation_launches/` (no raw data); `accidental_test_launch/` (no scientific forwards) | verified |
| Interim look | `recovery/INTERIM_ANALYSIS.md`, `interim_analysis.json` | verified |
| Natural-contrast reference | `ipr_03_integration/…/corrected_natural_contrasts.json` (pinned; pairwise, 3×25) | verified |
| T011 probes and T010 discovery states (readout scale) | `execution_records/t011/probes.json`, `t010_b_r1/…/primary/` | verified |
| "Concatenated 24-prompt dump" retained locally | not in repository | inaccessible (not needed: the per-invocation files are complete) |
| Geiping et al. 2025, recurrent depth / path independence | arXiv 2502.05171; NeurIPS 2025 | verified (primary source) |
| Xue et al. 2024, OpenMoE routing | arXiv 2402.01739 | verified (primary source) |
| Jiang et al. 2024, Mixtral routing analysis | arXiv 2401.04088 §5 | reported via secondary summary |
| Lu et al. 2025, probing Huginn across recurrent blocks | arXiv 2507.02199 | verified (abstract) |

My re-analysis script and output are attached (`ipr04_reanalysis.py`, `ipr04_reanalysis_output.json`).

### A.3 Executive assessment

**Integrity is high.** Hashes, sample membership, numerical fidelity and mechanical clamp/replay integrity all verify. The registered estimands reproduce exactly from the raw data. There is no duplicated or selectively retained measurement.

**The no-go decision is scientifically justified and I uphold it.** The core conclusions survive my independent challenge:

- **H1 specificity is not supported.** Averaged over both signs, the treatment ranks **12th of 25 directions** on routing TVD. Every control-relative interval includes zero.
- **H2 is not supported.**
- **H3 cannot be classified.**

Four interpretive points in the synthesis are wrong or materially incomplete, and must be corrected before the evidence supports a manuscript:

1. **The H2/H3 nulls are dominated by signal attenuation.** The intervention's own trace at the iteration-2 readout is only about 0.03 natural SD. This is consistent with the path independence designed into recurrent-depth models.
2. **The natural-pattern argument mixes sign-symmetric and directional components, and compares against arbitrary-sign controls.** Corrected, it is stronger evidence of a **lexical** explanation, but not for the reasons given.
3. **Shared-draw variance is missing from the registered intervals.** Two of the three "entirely below zero" claims do not survive it.
4. **No instrument-level specificity positive control ever passed.** This limits how strongly the H1 nulls can be read.

A qualified negative-results manuscript is warranted after these corrections. It must not claim absence of affective feedback.

### A.4 Findings

No Critical findings.

---

**IPR-04-F1**

- **Severity:** Major
- **Statement:** H2/H3 are presented as "not supported" and "inconclusive" without reporting that the intervention barely reaches the readout. As a result the tests are uninformative about *relative* feedback, while they tightly bound *absolute* feedback.
- **Evidence:**
  - Natural readout SD at iteration 2 is 3.88 logits (discovery, fold-averaged, in-sample).
  - Treatment total effect at iteration 2: B−A(+k) = +0.110 logits; B−A(−k) = −0.095; odd total effect 0.103 [0.050, 0.155] = **0.026 SD**.
  - At the injection site the same 1-SD intervention shifts the iteration-0 readout by about 1.23 SD. About 2% persists to iteration 2.
  - The treatment-specific trace is detectable: treatment − control odd total = 0.115 [0.058, 0.172] logits.
  - C−A = 0.025 SD.
  - The registered H3 odd effect is 0.0034 SD, 95% CI **[−0.008, +0.015] SD**. That lies entirely inside the protocol's provisional 0.1–0.2 SD equivalence bounds (RESEARCH_PROTOCOL l.238).
  - Geiping et al. (2025) state that the recurrent design promotes convergence to a steady state independent of initialization (path independence).
- **Scientific consequences:**
  - Calling H3 "inconclusive" understates what the data show. The design cannot detect feedback that is a substantial fraction of the persisting signal, because the signal itself is about 0.03 SD.
  - Absolute routing-mediated readout effects above about 0.015 SD are excluded under the tested conditions (exploratory).
  - The C−A "fixed-routing propagation" effect is real but small (0.025 SD). It should not be presented as a substantive alternative mechanism.
  - Attenuation is the strongest competing explanation for the H2/H3 nulls.
- **Remediation:** Report B−A, C−A, D−A and the odd total effect in natural readout SD, with out-of-fold SD. State the attenuation ratio. Reframe H2/H3: "uninformative about feedback relative to the persisting signal; absolute effects bounded at the reported upper limits." Say explicitly that the equivalence bounds remain provisional.
- **Measurable acceptance criteria:**
  - The synthesis reports these quantities with intervals and matches the attached re-analysis within 1e-6.
  - The H3 text states both the bound and the attenuation caveat.

---

**IPR-04-F2**

- **Severity:** Major
- **Statement:** The H1 natural-pattern specificity analysis is confounded by design, so the stated conclusion ("treatment less aligned than isotropic and both lexical families") rests partly on invalid comparisons.
- **Evidence:**
  - `analysis.py` uses only +k shifts, B(+k)−A. These mix a sign-symmetric response to any perturbation (the even component) with the direction-specific response (the odd component).
  - Across all 24 control directions, the even component has positive cosine with the natural pattern (mean +0.060). Generic perturbation responses therefore partly resemble the natural contrast.
  - Isotropic, covariance-shaped and semantic draws have arbitrary sign. With 4 draws, their family-mean cosine depends on sign luck: isotropic mean odd is 0.136 versus mean |odd| 0.150, so 3–4 of 4 happen to be positive.
  - **Odd-component re-analysis:**
    - Treatment cosine is **−0.020 [−0.105, 0.064]**, the smallest |cosine| of all 25 directions.
    - All four lexical-desperation draws share one sign, |cosine| 0.24. Their sign is meaningful by construction.
- **Scientific consequences:**
  - Comparisons against arbitrary-sign families cannot support or refute specificity.
  - The valid reading: the affect direction's directional routing shift does not resemble the natural desperation-vs-other routing contrast. Lexical-desperation directions do.
  - This points to a **lexically driven natural routing contrast**, consistent with token-identity-dominated routing in MoEs (Xue et al. 2024).
- **Remediation:** Add the odd/even decomposition for every direction. Restrict sign-sensitive comparisons to sign-meaningful families (lexical, discriminant). Replace the "isotropic" contrast claim. State the sign convention of the natural contrast.
- **Measurable acceptance criteria:**
  - The synthesis reports treatment odd cosine, family odd/|odd|/even cosines and the treatment's rank.
  - The text no longer cites arbitrary-sign families as evidence.

---

**IPR-04-F3**

- **Severity:** Major
- **Statement:** The registered family intervals ignore shared-draw variance, although IPR-03-A condition C2 required an interval that carries draw variance.
- **Evidence:**
  - `stats.aggregate_topic_contrast` computes a topic-level t-interval of treatment minus the 4-draw mean, treating the draws as fixed.
  - I re-estimated the intervals with crossed topic × draw variance (Satterthwaite df).
  - Natural-cosine contrasts:
    - isotropic: [−0.338, +0.063], previously [−0.270, −0.005];
    - lexical relaxation: [−0.423, +0.153], previously [−0.252, −0.018];
    - lexical desperation: [−0.383, −0.065], still below zero.
  - TVD family contrasts all still include zero; isotropic is [−0.0008, 0.0436].
- **Scientific consequences:** Of the synthesis's three "entirely below zero" natural-cosine contrasts, two do not hold at the family level.
- **Remediation:** Report crossed-variance intervals as the family-level uncertainty, and keep the topic-only intervals as draw-conditional. Correct the text.
- **Measurable acceptance criteria:** Crossed intervals are reported for all family contrasts (TVD, natural cosine, H2, H3), and the claims match them.

---

**IPR-04-F4**

- **Severity:** Major (for manuscript claims; does not affect the no-go)
- **Statement:** Negative inference on H1 specificity lacks a demonstrated specificity positive control.
- **Evidence:**
  - P2-F1 never passed: the integration-era FAIL, the prospective numerical FAIL and the relative-dose integrity FAIL.
  - The isotropic sensitivity criterion (mean TVD 0.042 ≥ 0.02) shows that routing moves, not that the design can detect a *specific* effect.
  - Retrospective partial mitigation: the lexical-desperation draws show sign-consistent natural-pattern alignment (F2). The apparatus can therefore register directional pattern correspondence.
- **Scientific consequences:** "Affect directions do not specifically modulate routing" cannot be distinguished from "this design cannot elicit specific modulation at this site, dose and window", except through the retrospective lexical observation.
- **Remediation:** Any manuscript must state the positive-control history and present the lexical result as retrospective.
- **Measurable acceptance criteria:** The claims section contains this limitation verbatim in substance.

---

**IPR-04-F5**

- **Severity:** Minor
- **Statement:** H1 TVD and natural correspondence use +k only; the −k half of the data is unused.
- **Evidence:**
  - Treatment TVD at −k is 0.033 [0.006, 0.060], against 0.063 at +k.
  - Averaged over both signs, the treatment is 0.048 and ranks 12th of 25. The top directions are a covariance-shaped draw (0.101) and the frustration discriminant (0.077).
- **Scientific consequences:** None for the conclusion. The both-sign view strengthens it.
- **Remediation:** Report both-sign results as sensitivity.
- **Measurable acceptance criteria:** The rank and the −k values are reported.

---

**IPR-04-F6**

- **Severity:** Minor
- **Statement:** The record states that the incomplete recovery is "not pooled". In fact invocation 0000 of that FAIL-classified recovery (commit `2214704`) supplies 4 of the 24 prompts.
- **Evidence:**
  - A descriptive interim look at those 4 prompts preceded the continuation decision. The ceiling was then raised from $5.00 to $5.50.
  - I verified that the design is unchanged, that the failed launches left no raw data, and that no prompt was measured twice.
- **Scientific consequences:** Low, given null outcomes, but it is a disclosure obligation.
- **Remediation:** Correct the synthesis, and disclose the interim look and the ceiling change in any manuscript.
- **Measurable acceptance criteria:** The text is corrected.

---

**IPR-04-F7**

- **Severity:** Minor
- **Statement:** Topic heterogeneity in H1 is largely prompt-level generic sensitivity.
- **Evidence:**
  - Per prompt, treatment TVD correlates with isotropic TVD at r = 0.65.
  - It does not correlate with the baseline 2nd–3rd routing margin (r ≈ 0).
- **Scientific consequences:** Heterogeneity supports the generic-sensitivity explanation. It should be stated as such, not as an unexplained competing factor.
- **Remediation:** Add this to §6 of the synthesis.
- **Measurable acceptance criteria:** Reported.

---

**IPR-04-F8**

- **Severity:** Minor
- **Statement:** Readout validity caveats are not stated.
- **Evidence:**
  - Fold-averaged T011 probes score discovery states in-sample, which slightly inflates the SD.
  - The iteration-2 readout relies on a per-iteration probe. Probe interpretability in Huginn varies across recurrent blocks (Lu et al. 2025).
  - The readout–steering activation cosine is 0.419 at iteration 2.
- **Scientific consequences:** Modest. It bears on F1's scale.
- **Remediation:** Report the out-of-fold readout SD, and state these caveats.
- **Measurable acceptance criteria:** Reported.

---

**IPR-04-F9**

- **Severity:** Minor
- **Statement:** Governance events need methods disclosure.
- **Evidence:**
  - An accidental paid GPU launch from pytest ($0.0014; no scientific forwards).
  - Execution across four commits, with diffs limited to lifecycle and supervision (verified).
  - The original packaging FAIL.
- **Scientific consequences:** None for the estimates.
- **Remediation:** Include these in the reproducibility section.
- **Measurable acceptance criteria:** Present in any manuscript.

---

**IPR-04-A1 (Advisory).** Frame the competing explanations with primary literature:
- token-identity-dominated routing (Xue et al. 2024);
- routing following syntax more than topic (Jiang et al. 2024);
- path independence in recurrent depth (Geiping et al. 2025).

**IPR-04-A2 (Advisory).** Present the full failure chronology in the manuscript, including the integration-era P2-F1/P2-F2 failures, and keep exploratory labeling throughout.

**IPR-04-A3 (Advisory).** If reformulation is ever authorized, the data point to two questions: how fast single-shot perturbations decay across iterations, and lexical drivers of routing. Not recommended under this task.

### A.5 Alternative explanations

Strongest first:

1. **Attenuation under path-independent recurrence.** This covers H2/H3. Only about 2% of the readout shift persists to iteration 2 (F1).
2. **Generic perturbation sensitivity.** This covers H1 magnitude. The treatment ranks 12th of 25, and prompt-level sensitivity explains the heterogeneity (F5, F7).
3. **Lexical drivers of natural routing differences.** This covers H1 pattern. Lexical-desperation directions align with the natural contrast and the affect direction does not (F2). It is consistent with token-dominated MoE routing.
4. **Insufficient design specificity.** No passed positive control (F4).

Discriminant overlap and attention or reinjection pathways remain possible but are subordinate to these.

### A.6 Unverified or inaccessible evidence

- The locally retained concatenated dump is not in the repository. It is not needed.
- Jiang et al. (2024) was checked only through a secondary summary.
- The readout SD is in-sample (F8).
- The natural-contrast sign convention is assumed to be desperation minus comparison. F2's magnitude conclusions do not depend on it.

### A.7 Final verdict

**FAIL — REMEDIATION REQUIRED.**

The remediation is documentary only: $0, no new experiments. F1–F4 must be corrected in the synthesis and claim limits, and independently verified, before the qualified negative-results manuscript proceeds.

- **The no-go decision is upheld.** Scaling is not justified. More prompts or draws would not address attenuation, the lexical confound or the missing specificity control.
- **Proceeding to confirmation is not justified.**
- **Manuscript:** a qualified negative-results report is warranted once F1–F4 are corrected. Claims must be limited to "no evidence of affect-specific routing modulation or routing-mediated feedback under the tested single-shot conditions, with bounded absolute effects". It must not claim absence of affective feedback.

---

## Section B — Research team (do not edit Section A)

### B.1 Research-lead response

Research-lead evaluation of these findings is pending. Cursor does not
accept, reject, or rewrite Section A. The original reviewer text, verdict
**FAIL — REMEDIATION REQUIRED**, and no-go finding are preserved above.

R002 archived the supplied report and evidence at `$0`. Documentary and
statistical corrections required by IPR-04 F1–F9 are recorded in
`docs/T017_R1_SYNTHESIS_CORRECTIONS.md` and
`execution_records/t017_r1/corrections.json`. The original T017 synthesis,
go/no-go recommendation, registered estimands and FAIL classifications are
unchanged. A separately titled T017-R1 instruction file was still not
found; corrections follow the supplied IPR-04 report and the authorized
R002 task text.

### B.2 Remediation evidence and verification status

| Finding ID | Remediation commit / evidence | Independently verified? | Status |
| --- | --- | --- | --- |
| IPR-04-F1 | `docs/T017_R1_SYNTHESIS_CORRECTIONS.md`; `docs/T017_R1_FINAL_REPORTING_SCOPE.md`; `reviews/IPR-04-F1-F4-CLOSURE-VERIFICATION.md` | Closure recomputation recorded; not a new external review | Absolute H3 bound and attenuation caveat completed; research-lead evaluation pending |
| IPR-04-F2 | same T017-R1 corrections; closure verification | Closure recomputation recorded; not a new external review | Odd/even correction verified against archived re-analysis; research-lead evaluation pending |
| IPR-04-F3 | same | Closure recomputation recorded; not a new external review | Crossed-interval claims verified; research-lead evaluation pending |
| IPR-04-F4 | same | Closure recomputation recorded; not a new external review | Positive-control limitation retained; absence claims forbidden; research-lead evaluation pending |
| IPR-04-F5 | `docs/T017_R1_SYNTHESIS_CORRECTIONS.md`; `execution_records/t017_r1/corrections.json` | No | Documentary correction recorded |
| IPR-04-F6 | same | No | Documentary correction recorded |
| IPR-04-F7 | same | No | Documentary correction recorded |
| IPR-04-F8 | same | No | Documentary correction recorded |
| IPR-04-F9 | same | No | Documentary correction recorded |

FINAL recomputed F1–F4 from archived measurements and matched the
IPR-04 re-analysis within `1e-6`. That record is
`reviews/IPR-04-F1-F4-CLOSURE-VERIFICATION.md`. It does not replace an
external review and does not clear the gate.

### B.3 Final gate decision

| Field | Value |
| --- | --- |
| Decision | NOT CLEARED — FAIL retained pending research-lead evaluation of FINAL closure verification |
| Decision date | |
| Decided by | Research lead recommendation; user retains final authority |
| Next authorized work | Final research-lead audit of campaign closure. IPR-04 remains uncleared. Subsequent research tasks are disabled. |


