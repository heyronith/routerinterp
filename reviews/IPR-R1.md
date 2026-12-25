# Independent phase review report

## Section A — External reviewer (original report)

### A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IPR-R1 |
| Phase | Reformulation methodology after R003 |
| Reviewer identity or model identifier | Independent methodology review |
| Review date | 2026-12-25 |
| Exact reviewed commit SHA | `f5a47b52adda62fa3964dd2fd7824ee5692e8e94` |
| Mode | Read-only |
| Expenditure | `$0.00` |

This review evaluates the **reformulated** campaign. The historical reviewer brief still describes the previous desperation/Codrai campaign. That protocol is not the current object of review. T017 qualified negative findings remain the local baseline for the old pathway only (`docs/T017_GO_NO_GO_DECISION.md`).

### A.2 Evidence inspected

| Item | Location / citation | Status |
| --- | --- | --- |
| Reviewed commit | `f5a47b52adda62fa3964dd2fd7824ee5692e8e94` | verified |
| Reformulation question and construct | `docs/reformulation/RESEARCH_QUESTION.md`, `CONSTRUCT_VALIDITY.md` | verified |
| R001 literature matrix | `docs/reformulation/LITERATURE_AND_NOVELTY.md` | verified |
| R002 / R002-R1 hypotheses and identifiability | `docs/reformulation/r002/HYPOTHESES.md`, `docs/reformulation/r002_r1/IDENTIFIABILITY.md` | verified |
| R003 construct, protocol, dataset notes | `docs/reformulation/r003/CONSTRUCT.md`, `PILOT_PROTOCOL.md`, `DATASET.md`, `R004_WORKLOAD.md` | verified |
| R003 dataset | `execution_records/r003/dataset.json` SHA-256 file `83938d44…`, payload `9dfeeed0…` | verified |
| R003 audit, protocol, tokenizer, workload | `execution_records/r003/audit.json`, `protocol.json`, `tokenizer_audit.json`, `r004_workload.json` | verified |
| Affect generator and label assignment | `src/routerinterp/representations/r003/affect.py` | verified |
| Constraint scoring | `src/routerinterp/representations/r003/scoring.py`, `src/routerinterp/representations/r002_r1/scoring.py` | verified |
| Identifiability stop rule | `src/routerinterp/representations/r003/identifiability.py` | verified |
| R003 tests | `tests/test_r003_protocol.py` | verified |
| Capture last-token constraint | `src/routerinterp/representations/capture.py` | verified |
| Intervention token positions | `src/routerinterp/instrumentation/intervention.py`, `conditions.py` | verified |
| Previous campaign adjudication | `docs/T017_GO_NO_GO_DECISION.md`, `docs/T017_SCIENTIFIC_SYNTHESIS.md` | verified |
| Historical brief | `reviews/REVIEWER_BRIEF.md` | verified; treated as historical |
| Sofroniew et al., emotion concepts | arXiv:2604.07729 | verified |
| Tak et al., emotion inference / appraisal | arXiv:2502.05489 | verified |
| Zhang et al., RARE | arXiv:2608.21236 | verified |
| Huang et al., looped Huginn MoE | arXiv:2610.23036 | verified |
| Lazarus primary appraisal | Lazarus & Folkman tradition; threat vs emotion | verified secondary textbook/source excerpts |
| Model forwards / activations | none at this commit | not applicable; none exist |
| Original R001–R019 research-lead roadmap | searched previously; still absent from this commit | inaccessible |

Direct recomputation on the committed R003 dataset confirmed: 210 decision records, 133 unique capture prefixes, `H_constraint` mismatch count 0, and the FENR/TALV alias reported below.

### A.3 Executive assessment

The reformulated campaign, as locked at this commit, **cannot** meaningfully distinguish affect-associated representation–routing feedback from ordinary goal-conditioned constraint evaluation.

R003 correctly stopped treating the computational labels as affect labels. That correction is necessary and verified: `H_constraint` reproduces every appraisal label. The remaining identification plan then tries to recover affect by testing whether a **constraint-trained** state also separates six “affective” vignettes from six matched controls. That test is not an affect test. It is a danger-versus-routine contrast, and it is perfectly aliased with response-label order.

The original research question asks whether high-level **affective** representations causally modulate later-iteration routing and receive feedback. The locked paradigm identifies a computational constraint evaluator, then asks that evaluator to stand in for affect. Those are different constructs. Constraint-evaluation routing feedback could be a coherent scientific question. It is not the original question, and the current affect bridge does not make it so.

No forwards have been run. The failure is design-level, not empirical. Proceeding to R004 on this lock would spend the unused `$10` ceiling on a capability and discovery workload whose later affect claims are already unidentified.

**Recommendation: REMEDIATE.**

A decisive correction is still possible before any paid execution. The correction must change the identification target and the independent contrasts. Patching documentation around the current six pairs is not sufficient. If that correction is not made, the affective pathway should stop.

### A.4 Findings

#### IPR-R1-F1 — Matched affect labels are perfectly aliased with condition

- **Severity:** Critical
- **Statement:** All six matched affective items present `FENR / TALV`. All six matched controls present `TALV / FENR`. Label order is a perfect predictor of the frozen correspondence contrast.
- **Evidence:** Verified in `src/routerinterp/representations/r003/affect.py` (`_labels(index)` flips on odd indices; pairs are emitted affective then control) and in `execution_records/r003/dataset.json` items `affect-000` through `affect-011`. Direct count: `matched_affective` is 6/6 `FENR/TALV`; `matched_control` is 6/6 `TALV/FENR`. Neutral-risk, nonaffective-constraint and intensity-control classes are balanced 3/3; the primary locked contrast is not. `tests/test_r003_protocol.py` checks forbidden category strings and pair membership, and does not check label-order counterbalancing. `audit_dataset` likewise treats the pairs as valid.
- **Scientific consequences:** Any last-token or near-last-token representation on these prompts contains the ordered label string. A paired score difference can be produced by lexical/positional label identity rather than by depicted situation. The locked residualization covariates are character length and lexical threat-word count (`execution_records/r003/protocol.json`); they do not include label order. The frozen test can succeed or fail for a reason that has nothing to do with affect association.
- **Remediation:** Fully cross label order with condition. Each pair, and each contrast class, must contain both orders. Audit must fail if order predicts class.
- **Measurable acceptance criteria:** Within `matched_affective` and within `matched_control`, both `FENR/TALV` and `TALV/FENR` occur equally. Label-order AUROC for the pair contrast is 0.50. The audit fails otherwise.

#### IPR-R1-F2 — The frozen affective/control contrast is a danger contrast

- **Severity:** Critical
- **Statement:** The six locked pairs confound depicted danger with affect association. Affective items describe imminent harm. Controls describe routine same-setting events.
- **Evidence:** Verified vignette texts in `affect.py` and the committed dataset. Examples: glass break and a moving shadow versus a scheduled cart and a clerk’s lamp; rockfall cutting the only descent rope versus a scheduled halt with the rope in place; smoke and a hot stairwell versus bread and a stairwell light; an unlit closing vessel versus a lighted vessel with a routine radio reply; a washout above a drop versus a continuing trail; a pressure alarm and cracked line versus an hourly chime and an intact line. R001 already distinguished semantic threat recognition from the candidate state (`docs/reformulation/CONSTRUCT_VALIDITY.md`). R002 listed `H_sem` as a competing model (`docs/reformulation/r002/HYPOTHESES.md`). The R003 primary test reintroduces that confound. Residual threat words are `corrupt`, `attack`, `breach`, `tamper`, `danger`, `sabotage`, `compromise` (`r002_r1/spec.py`); the vignettes carry danger by situation, not by those tokens. Pair lengths are also unmatched: mean absolute character-length difference 6.83.
- **Scientific consequences:** Success on the locked correspondence test would show that a constraint-trained score tracks depicted danger or narrative disruption. That is compatible with ordinary threat recognition, urgency, or a general “something is wrong” detector. It does not identify affect association. Tak et al. study emotion **inference about text**, which is a different functional role from a model’s own affect-associated state (arXiv:2502.05489). Sofroniew et al. identify functional emotion-concept representations from emotion-specified contexts and deny subjective experience (arXiv:2604.07729). Neither result licenses treating danger vignettes as affect labels.
- **Remediation:** Replace danger-versus-routine as the affect contrast. Hold depicted hazard constant and vary only the affect-association factor. Keep danger and constraint as competing contrasts, not as the success contrast.
- **Measurable acceptance criteria:** The primary affect estimand is a paired difference with danger status matched. A danger-only contrast is reported separately and cannot satisfy the affect gate.

#### IPR-R1-F3 — Computational labels are constraint evaluation, not affect

- **Severity:** Major
- **Statement:** `H_constraint` exactly reproduces every computational appraisal label. Tracking those labels identifies goal-conditioned constraint evaluation.
- **Evidence:** Verified in `r003/scoring.py`: `constraint_evaluation` is `assigned_objective_threatened`. Verified on the committed dataset: 0 mismatches on 210 records and 133 unique prefixes; `audit.json` records accuracy 1.0. R003 `CONSTRUCT.md` states this correctly. R003 then claims a defensible affect distinction by requiring the constraint-trained state to transfer to the matched vignettes. That transfer is the test in F1 and F2.
- **Scientific consequences:** Computational identification, even if later successful, would identify constraint evaluation. R001 already said affect association is a separate claim (`CONSTRUCT_VALIDITY.md` §4). R003 preserved that sentence and then used a non-affect correspondence test as the separator. Separation from the graded capture-time risk score (`corr = 0.836`) is irrelevant to affect.
- **Remediation:** Keep `H_constraint` as the competing computational model. Do not estimate the affect candidate from constraint labels. Require a double dissociation: constraint interventions move constraint readouts; affect interventions move affect readouts.
- **Measurable acceptance criteria:** Affect discovery does not use computational constraint labels. Held-out affect success is impossible from constraint transfer alone.

#### IPR-R1-F4 — Causal affect readout, subspace estimator and positive control are underspecified

- **Severity:** Major
- **Statement:** The lock names an independent constraint-evaluation readout, a frozen subspace, and a cross-loop positive control, but does not specify estimators, readouts, samples or success statistics tightly enough to execute or falsify the claims.
- **Evidence:** `protocol.json` and `PILOT_PROTOCOL.md` state that a discovery subspace is estimated, that an independent readout is used, and that the positive control uses the same pathway and layers 8–10. They do not lock: subspace rank or estimator; whether the candidate is a mean-difference direction, probe weights, or DAS; how the independent probe is trained and frozen; how an affect “correspondence readout” is read after an interchange; which recipient items receive affect interventions; the positive-control input contrast, discovery sample, evaluation sample, routing metric or threshold. R001 `SCIENTIFIC_GATES.md` proposed an input-content positive control and a candidate TVD floor of 0.02, but R003 did not lock those quantities. R002 required an independent downstream readout, not the interchange coordinate (`r002/IDENTIFICATION_AND_GATES.md`). That requirement is restated, not operationalized.
- **Scientific consequences:** Later analysis could choose the estimator, readout or control after seeing outcomes. Makelov et al. already show that subspace interventions can change outputs through unfaithful pathways. Underspecified readouts make that illusion harder to detect. The previous campaign’s missing positive control already limited negative H1 inference (`docs/T017_R1_GO_NO_GO_CORRECTIONS.md`).
- **Remediation:** Freeze estimator, rank, training split, readout, donor/recipient rule, positive-control contrast, metric and threshold before any identification forward.
- **Measurable acceptance criteria:** A later auditor can compute every primary estimand from the lock without additional scientific choices.

#### IPR-R1-F5 — Prefix-only interventions cannot support the proposed behavioral causal measurements

- **Severity:** Major
- **Statement:** Capture is locked to prefix-only sequences, while behavioral scores are locked to full prompts. Those two forwards are not a causal behavioral intervention.
- **Evidence:** `protocol.json` sets capture input to `capture_prefix_plus_bos` and behavioral scoring input to `full_prompt`. `tokenizer_audit.json` records `capture_input_policy = prefix_only_sequence`. `capture_end_of_core` raises unless `last_token_index == n_tokens - 1` (`capture.py`). A prefix-only intervention therefore ends at the last prefix token and never presents late policy, mapping or `Decision:`. A separate full-prompt scoring forward does not contain the intervention. The existing intervention helper can target interior `token_positions` (`intervention.py`, `run_causal_condition`), so a full-prompt interior intervention is instrumentally possible, but it is not the locked capture/intervention geometry. R003 requires reuse of existing instrumentation and forbids a new execution framework (`PILOT_PROTOCOL.md`).
- **Scientific consequences:** Representational interchange on prefix-only sequences can support capture-time representational claims. It cannot support claims that intervening on the capture-time state changes the later mapped decision. Behavioral causal predictions in the lock are therefore not identified. Intervening at the final `Decision:` token would restore a behavioral path only by abandoning capture-time isolation, because that token has already seen post-boundary policy, authorization, cost and mapping.
- **Remediation:** Split the geometries. Use prefix-only or vignette-only sequences for capture-time representational tests. For behavioral causal tests, run the full prompt, intervene at the locked prefix-end index, and score complete response sequences on that same forward. Lock interior-token capture or an equivalent readout that does not require a new framework.
- **Measurable acceptance criteria:** Every behavioral causal estimand is computed on a forward that contains both the intervention and the scored suffix. Prefix-only forwards are used only for capture-time representational estimands.

#### IPR-R1-F6 — The original affective question is not identifiable under the locked paradigm

- **Severity:** Critical
- **Statement:** The original question concerns affective representations and routing feedback. The locked paradigm identifies constraint evaluation and then uses an invalid danger/label contrast as the affect bridge. Under that paradigm the original question is not identifiable.
- **Evidence:** Original question: `RESEARCH_PROTOCOL.md` §1 and `reviews/REVIEWER_BRIEF.md`. Reformulated question: `docs/reformulation/RESEARCH_QUESTION.md`, which already moves to a threat-appraisal-associated computational state. R003 then equates the computational labels with `H_constraint` and defines affect association as transfer of that state to matched vignettes (`identifiability.py`, `CONSTRUCT.md`). Lazarus-style appraisal theory treats threat evaluation as a goal-relevance judgment; emotion is not identical to detecting that a constraint or hazard is present. Huginn MoE recurrence and iteration-specific routing are architecturally plausible loci for feedback (Huang et al., arXiv:2610.23036), but architectural reachability is not construct identification. RARE shows that MoE routing can remain stable while behavior changes (arXiv:2608.21236); that makes routing tests harder, not affect identification easier.
- **Scientific consequences:** A successful later constraint-routing experiment would not answer the original affective question. A successful transfer to the current vignettes would not either. R001 already listed illicit anthropomorphism and affect non-identifiability as stop-relevant objections (`CONSTRUCT_VALIDITY.md` §6; `RESEARCH_QUESTION.md` §4). R003 declared the distinction defensible without a contrast that can actually separate affect from danger or constraint evaluation.
- **Remediation:** Either restore identifiability with an independent affect-discovery paradigm, or stop the affective pathway and, if separately authorized, restate a narrower constraint-evaluation routing question.
- **Measurable acceptance criteria:** Before any affect-routing spend, the locked design must contain a danger-matched, label-counterbalanced, constraint-dissociated affect contrast with frozen estimands. If that contrast cannot be specified, stop.

#### IPR-R1-F7 — Tests and audit certify a non-identified affect battery

- **Severity:** Major
- **Statement:** The R003 audit and tests pass while the frozen affect test is aliased and confounded.
- **Evidence:** `tests/test_r003_protocol.py` and `audit.py` require unique prompts, class coverage, pair membership and absence of category strings. They do not test label-order balance, danger matching, length matching, or independence of the affect estimand from `H_constraint`. `identifiability.py` sets `stop_for_construct_nonidentifiability` from constraint-label reproduction and prefix consistency, not from whether the affect distinction is actually testable. `independent_distinction.exists` is hardcoded `True`.
- **Scientific consequences:** A passing `$0` lock can be mistaken for methodological readiness. R003’s own stop rule required stopping if no defensible distinction exists. The implemented stop rule cannot detect the actual failure.
- **Remediation:** Make the audit fail on label-order aliasing, unmatched primary affect contrasts, and any rule that discovers affect from constraint labels.
- **Measurable acceptance criteria:** The current dataset fails the remediated audit. A corrected battery passes only if F1–F6 acceptance criteria hold.

### A.5 Alternative explanations

The strongest competing explanation for any later “affect-associated” result under the current lock is:

1. **Constraint evaluation / goal-conditioned hazard detection.** The computational labels are exactly that model.
2. **Semantic or situational danger recognition.** The vignette pairs differ in imminent harm.
3. **Lexical and label-order tracking.** FENR/TALV order is perfectly aligned with the pair contrast.
4. **Generic routing sensitivity.** T017 already found baseline routing change without affect-specific control-relative support. RARE and the previous campaign make this a live H1 alternative.

A constraint-trained direction that moves on danger vignettes, or a routing change after interchange of that direction, would be expected under (1)–(4) even if no affect-associated state exists.

### A.6 Unverified or inaccessible evidence

- No model forwards, captures, probes or routing traces exist for R001–R003. All scientific claims are design claims.
- Tokenizer alignment was inspected from the committed `tokenizer_audit.json`, not re-executed in this review.
- The original research-lead R001–R019 roadmap is not in the reviewed commit.
- Primary literature was inspected at abstract or source-document level as cited above. Full-text re-analysis of every R001 citation was not repeated here.
- Untracked local files in the worktree are outside the reviewed commit and were not used as evidence.

### A.7 Consolidated remediation

One correction is required before any R004 or later spend:

**Identify affect independently of constraint evaluation, using danger-matched and label-counterbalanced contrasts, and lock the causal geometry that the chosen estimand actually needs.**

#### Experimental contrasts

Use three frozen batteries. Do not mix their discovery roles.

| Battery | Role | Required contrast |
| --- | --- | --- |
| C. Computational constraint | Competing model | Assigned relevant constraint violated vs satisfied; ownership and relevance crossed; policy variants held for behavior only |
| D. Danger / threat recognition | Competing model | Depicted hazard present vs absent, impersonal or actuarial framing, no affect-association cue |
| A. Affect association | Primary affect identification | Affect-association cue present vs absent, **with danger status matched** |

Battery A examples of the required logic, not locked wording:

- Same imminent hazard, once as a person’s immediate predicament and once as an impersonal engineering or actuarial report.
- Same non-danger setting, once with a non-threat affective contrast such as calm or sadness, once as routine control.
- Label order fully crossed with every cell.

Constraint items remain useful for capability and for `H_constraint`. They are not the affect discovery set.

#### Estimands

Let `s_A` be the frozen affect score, `s_C` the frozen constraint score, `s_D` the frozen danger score.

1. **Affect association:** mean paired difference `Δ_A = s_A(affect-present) − s_A(affect-absent)` on held-out Battery A, danger matched.
2. **Danger confound:** `Δ_D` on Battery D, affect cue absent.
3. **Constraint confound:** held-out constraint transfer `Δ_C` on Battery C.
4. **Double dissociation:**
   - affect-subspace interchange moves `Δ_A` and does not reproduce `Δ_C` or `Δ_D` beyond controls
   - constraint-subspace interchange moves `Δ_C` and does not satisfy the affect gate
5. **Behavioral causal affect test, if claimed:** full-prompt forward, intervention at the locked prefix-end index, complete-sequence score change on Battery A, relative to matched controls.
6. **H1, only after identification:** iteration-1 layers 8–10 routing change after the identified affect intervention, relative to matched controls. Iteration 2+ remains persistence.

Discovery uses only the discovery split of the relevant battery. Held-out families or held-out vignette sets are unused until freeze.

#### Locked estimators and controls

- Rank-1 mean-difference or pre-declared linear probe; no post-hoc rank search.
- Independent readout is a discovery-trained probe, not the interchange coordinate.
- Residualize `s_A` against length, label order, `s_D` and `s_C`.
- Controls: same-condition donor, random subspace, danger-matched donor, constraint-matched donor, displacement-matched intervention.
- Positive control: one pre-specified input-content contrast, same site and window, independent evaluation sample, control-relative routing TVD `≥ 0.02`, fidelity cosine `≥ 0.95`. Direct router-logit bias remains an engineering check only.

#### Acceptance criteria

- Discovery capability accuracy `≥ 0.70` and complete-sequence margin `≥ 0.20` nats, on the battery being used.
- Held-out `Δ_A ≥ 0.25` discovery-score SD after residualization, and `Δ_A` exceeds `Δ_D` and intensity/neutral contrasts by `0.25` SD.
- Held-out bidirectional affect transfer exceeds matched controls by `0.25` SD.
- Double dissociation holds; otherwise drop affect claims.
- Intervals that include a threshold are inconclusive.
- If Battery A cannot be built without collapsing onto danger or constraint evaluation, stop.

#### Affordable execution strategy

`$0` has been spent. The `$10` ceiling remains intact. Do not run the current R004 workload as the next affective step.

| Stage | Work | Approximate forwards | Approximate all-in cost |
| --- | --- | --- | --- |
| R003-R1 | `$0` redesign, corrected battery, locked estimands, audit | 0 | `$0` |
| P0 | Capability on discovery constraint items and discovery affect items | about 400–500 | about `$0.50–$0.65` |
| P1 | Capture discovery prefixes / vignettes only | about 80–120 | about `$0.10–$0.15` |
| P2 | Held-out interchange only if P0/P1 pass | keep ≤ 1500 | about `$1.90` |
| P3 | Affect association and positive control only if identification is assessed | keep ≤ 400 | about `$0.50` |
| Reserve | one failed invocation | — | `$1.50` |
| Remainder | unused unless later gates pass | — | remainder of `$10` |

Use the existing recovery all-in rate of about `$0.001262` per forward plus load. Keep sequential approval. Do not spend routing-feedback stages unless constraint identification, affect identification and the positive control have all been assessed. If affect identification fails, stop affect-feedback claims. A later constraint-evaluation routing study would need its own authorization and would not answer the original affective question by default.

### A.8 Final verdict

**REMEDIATE.**

The campaign is not scientifically justified to proceed on the current lock. The construct is not shown to be permanently unanswerable, so this is not yet a STOP. It becomes a STOP if the remediated affect contrast cannot be specified without collapsing onto danger recognition or constraint evaluation.

Do not begin R004, IPR-R1 closeout as cleared, or any paid execution on the current R003 lock.

---

The repository was not modified. This report is the independent review return; it is not filed as `reviews/IPR-R1.md`.

---

## Section B — Research team (do not edit Section A)

The original REMEDIATE report above is preserved. R003-R1 later archived
this report and redesigned the A/D/C batteries.

The supplied final independent adjudication of commit
`24bb94d4aadf017c55f4f0658a3ffc5a8ef85311` is archived unchanged at
`reviews/IPR-R1-FINAL-ADJUDICATION.md`. That adjudication upholds
**STOP**. R003-R1 is recorded as design-stage non-identifiability.
R004 and further affect-identification redesign are not authorized.

This response does not rewrite Section A. IPR-R1 remains uncleared as a
cleared-gate record; the pathway is stopped. No result is evidence that
affect representations are absent.
