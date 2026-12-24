# IPR-03-A — Independent exploratory protocol review

This archive records the independent read-only review of commit `a6b5c24212da6516659a26250fc69f1e4e6ed537`. Section A is the original reviewer text. It is not a completed post-implementation review and it does not clear IPR-03.

## Section A — External reviewer

### A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IPR-03-A exploratory protocol review |
| Phase | Proposed amendment before T013 |
| Reviewer identity | Independent scientific reviewer |
| Review date | 2026-12-24 |
| Exact reviewed commit SHA | `a6b5c24212da6516659a26250fc69f1e4e6ed537` |

### A.2 Evidence inspected

| Item | Location | Status |
| --- | --- | --- |
| Proposed amendment and design | `docs/IPR-03-A_PROTOCOL_AMENDMENT.md`, `docs/IPR-03-A_EXPLORATORY_DESIGN.md` | verified |
| Locked design artifacts | `execution_records/ipr_03_a/` | verified |
| Amendment code | `src/routerinterp/representations/ipr03_a/` | verified |
| Protocol, causal spec, F-N2 lock | `RESEARCH_PROTOCOL.md`, `docs/CAUSAL_ESTIMAND_SPEC.md`, `execution_records/ipr_03_r1/fn2_lock.json` | verified |
| IPR-02 P2-F1/P2-F2 text | `reviews/IPR-02.md` | verified |
| Historical closeouts | prospective and relative-dose FAIL records | verified |
| T008 engineering positive control | `execution_records/t008_b/summary.json` | verified |
| T011 probes, directions, claim limits | `execution_records/t011/`, canonical directions, T012 claim boundaries | verified |
| Path-C A–D adapter and clamp defaults | `engineering_model.py`, `conditions.py` | verified |
| T010 discovery states and 16 Path-C calibration states | committed extraction and carried-state archives | verified |
| Development/validation narratives | not opened | inaccessible by design |
| Sealed test partition | not opened | inaccessible by design |
| Live Path-C evaluation-state fidelity | not yet run | inaccessible |

Read-only recomputation on committed artifacts:

- Activation-space probe direction is `coef / standardize_scale`. Iteration-0 mean cosine with the steering vector is `0.5541`, not the locked raw-coefficient cosine `0.5586`.
- Discovery all-category projection SD is `10.5597`; desperation-only discovery SD is `14.1825`.
- The 16 T010 discovery states used for calibration match the archived Path-C carried states to numerical noise.
- Evaluation pack wall time is `555.3 s`; 50% of the proposed `1200 s` timeout is `600 s`.

### A.3 Executive assessment

The hypothesis-first split is scientifically usable. Exploratory T013–T016 can seek interpretable causal evidence without another standalone expert-targeted P2-F1 campaign, provided T008 remains the pipeline positive control, historical FAIL records stay intact, and claims stay exploratory.

The current proposal is not yet scientifically locked. Several design statements are incomplete or historically inaccurate, and the reused Path-C adapter does not currently enforce the stated clamp window. Those are preregistration and execution-contract defects. They do not require a new standalone prerequisite experiment.

### A.4 Findings

**ID:** IPR-03-A-F1  
**Severity:** Major  
**Statement:** The amendment conflates IPR-02 P2-F1 with confirmatory H1/F-N2 superiority.  
**Evidence:** `reviews/IPR-02.md` defines P2-F1 as a representation-level expert-targeted positive control: a direction built to move expert *e*, at least 8 prompts, at least 3 doses, and at least 32 realized-norm-matched isotropic controls. Confirmatory H1 superiority is a different rule in `docs/CAUSAL_ESTIMAND_SPEC.md` and `fn2_lock.json`: affect-direction TVD versus isotropic, covariance-shaped, semantic, and lexical ensembles, plus discriminant-pattern specificity. The amendment states that “P2-F1 magnitude superiority against random, semantic and lexical ensembles remains a confirmatory H1 requirement.” That sentence rewrites P2-F1.  
**Scientific consequences:** Historical P2-F1 failures and the proposed exploratory exception become uninterpretable. F-N2 remains hash-locked at `n_min = 32` and “enforce before T013,” while the design uses 4 draws.  
**Remediation:** Separate three objects in the amendment: historical P2-F1, confirmatory H1/F-N2, and exploratory control-relative reporting. Suspend P2-F1 as an exploratory start gate only after that separation. Do not silently edit the F-N2 lock; version an exploratory exception that forbids confirmatory H1 claims and 32-draw tail language.  
**Acceptance:** Amendment text names P2-F1 exactly as IPR-02 defined it; H1/F-N2 remains the confirmatory rule; exploratory analysis records control comparisons without treating 4-draw results as F-N2 PASS.

**ID:** IPR-03-A-F2  
**Severity:** Major  
**Statement:** H3 readout distinctness is locked in standardized coefficient space, not activation space.  
**Evidence:** T011 `nested_logistic` fits on standardized features and stores `coef`, `standardize_mean`, and `standardize_scale`. Scoring in `readout.py` correctly applies stored standardization. Distinctness in `mean_probe_steering_cosine` compares raw `coef` with the activation-space steering vector. The activation-space map is `w = coef / scale`. Recomputed iteration-0 mean cosine is `0.5541`. Later iterations remain well below `0.95` after conversion.  
**Scientific consequences:** The locked `0.5586` is the wrong coordinate comparison. Scoring can still be valid, but the independence claim is not correctly preregistered.  
**Remediation:** Convert each fold coefficient vector to activation space before any distinctness cosine. Relock the cosine. Keep scoring as standardized logistic evaluation. Report distinctness at every H3 readout iteration, not only iteration 0.  
**Acceptance:** Distinctness uses `coef / scale`; locked cosine matches that computation; `|cosine| < 0.95` is checked at iterations used for H3.

**ID:** IPR-03-A-F3  
**Severity:** Major  
**Statement:** P2-F2 and realized-norm matching are not locked on the actual evaluation states.  
**Evidence:** CPU BF16 realization was checked only on 16 discovery calibration states for the target direction. Acceptance requires “live Path-C preflight on calibration states before validation analysis.” Validation activations do not yet exist. P2-F2 requires realized cosine and norm ratio on every intervention. Existing matcher `match_controls_on_realized_norm` uses a 5% realized-norm tolerance, but the amendment only says “match on realized_delta_norm.”  
**Scientific consequences:** Calibration success does not establish fidelity or matched controls on the 24 validation prompts. Unmatched or unrealized controls make H1–H3 contrasts uninterpretable.  
**Remediation:** Before analyzing a pack, capture the live Path-C carried state for that evaluation prompt, realize the locked dose, require both 0.95 thresholds, then match every control on that pack’s realized treatment norm using the existing matcher and a locked tolerance. Calibration checks remain a preflight, not a substitute. This is in-campaign measurement, not a new standalone experiment.  
**Acceptance:** Every analyzed treatment and control pack archives realized cosine, realized-norm ratio, and matched realized norms on the evaluation state actually intervened.

**ID:** IPR-03-A-F4  
**Severity:** Major  
**Statement:** Clamp/replay window, identity checks, and F-N3 replay metrics are not locked, and the reused adapter does not pass the measurement window into the clamp.  
**Evidence:** Design text requires clamp fidelity and coverage `>= 0.80` but never names clamp layers. Path-C `run_abcd_pack` measures layers 8–10, then calls `run_causal_condition` without `clamp_layer_ids`. Default clamp layers are the entire recurrent core. T008 and the causal spec use the primary window at layers 8–10. F-N3 remains open: replay-fidelity metrics are still due before T016. Acceptance requires clamp-to-self and replay-to-self, but those are unintervened identity runs, not treated C/D packs.  
**Scientific consequences:** H2/H3 estimands change if C/D freeze the whole core rather than the registered window. Replay interpretation is undefined without F-N3 metrics. Identity acceptance cannot be executed from the stated packs alone.  
**Remediation:** Lock primary clamp/replay to layers 8–10, `indices_and_weights`, next iteration after intervention. Pass that window into the adapter. Archive override sites. Define F-N3 metrics before T016: D-to-B routing reproduction, D−A versus B−A state/readout correspondence, and matched-control comparison. Budget explicit clamp-to-self and replay-to-self forwards.  
**Acceptance:** Override sites equal the locked window; identity checks pass on evaluation prompts; T016 analysis uses preregistered F-N3 metrics.

**ID:** IPR-03-A-F5  
**Severity:** Major  
**Statement:** The 12-topic / 4-draw analysis plan does not lock an exploratory estimator.  
**Evidence:** Design specifies topic aggregation and a 2,000-resample topic bootstrap, seed `20261225`. It does not define the control contrast for 4-draw ensembles, the signed versus unsigned routing statistic, multiplicity, or the inconclusive region. F-N2 uses topic-aggregated TVD, 32-draw ensembles, and Holm within the primary family. Four draws cannot support tail percentiles; the design correctly forbids that claim but does not replace it with a locked exploratory contrast.  
**Scientific consequences:** With 12 independent topics, intervals will be wide. An unlocked contrast invites post-hoc choice among mean, max, or sign tests.  
**Remediation:** Preregister exploratory statistics only: within-topic mean, then across 12 topics; compare target TVD and signed shift with the 4-draw ensemble mean and with each discriminant; report topic-clustered intervals; declare results exploratory and underpowered for confirmatory H1; do not treat nonsignificance as equivalence.  
**Acceptance:** One locked primary routing statistic, one locked control contrast, and an explicit exploratory claim boundary.

**ID:** IPR-03-A-F6  
**Severity:** Major  
**Statement:** The `$4` cost model is incomplete for the locked acceptance checks and has almost no timeout margin.  
**Evidence:** Cost counts 16 calibration A forwards plus, per prompt, A + B/C/D for 25 directions and 2 signs: 3,640 forwards, projected `$2.4163`. Baseline A is reused. That count omits clamp-to-self/replay-to-self forwards and any extra live evaluation-state capture if A is not reused for fidelity. Proposed timeout `1200 s` leaves `44.7 s` under the 50% wall rule. Historical 3600 s sequential peak is `$4.8048`, above `$4`.  
**Scientific consequences:** A later launch could exceed the planning ceiling or violate the runtime-fraction rule even if the scientific forwards fit. Acceptance checks that are required but unbudgeted will be skipped or will silently overrun.  
**Remediation:** Recost identity checks and evaluation-state fidelity. Keep `$4` as a planning ceiling only after that recost. Lock either a timeout with adequate 50% margin or an explicit reservation rule. Do not treat the `$4` figure as authorized spend.  
**Acceptance:** Itemized forwards include identity and fidelity work; projected spend and sequential peak remain within the stated ceiling under the locked timeout.

**ID:** IPR-03-A-F7  
**Severity:** Minor  
**Statement:** Desperation-only sampling and the all-category dose are usable only with tighter claim limits.  
**Evidence:** Sample rule is outcome-independent and partition-authenticated. All 24 prompts are desperation-labelled. Dose `10.5597` is 1.0× all-category discovery SD, 0.74× desperation-only SD, and about 10.7% of mean T010 state norm. Natural-contrast artifacts are discovery-only and have substantial matching attrition.  
**Scientific consequences:** The pilot can estimate intervention effects on already desperation-labelled validation prompts. It cannot estimate category-general effects or a within-sample desperation-versus-other natural contrast.  
**Remediation:** Lock those claim limits. Report dose relative to desperation-only SD. Use discovery natural contrasts only as a reference pattern, with attrition disclosed. Mixed-category sampling is optional, not required for this exploratory pilot.  
**Acceptance:** Design text restricts generalization to the sampled desperation prompts and records the dose-to-desperation-SD ratio.

**ID:** IPR-03-A-F8  
**Severity:** Minor  
**Statement:** Intervention iteration 0 is historically locked, but the representation is weaker there than at T011’s end-of-core iteration 7.  
**Evidence:** Prelaunch `SELECTED_ITERATION = 0`. T011 primary feasibility is iteration 7, probe AUROC `0.981`. Iteration 0 probe AUROC is `0.936` and direction AUROC `0.844`. Iteration 0 still meets the prelaunch AC12 joint rule.  
**Scientific consequences:** A null routing or feedback result at iteration 0 is not evidence about the later, stronger end-of-core representation.  
**Remediation:** Disclose the iteration-0 limitation. Do not retune iteration after seeing outcomes.  
**Acceptance:** Design states that the pilot tests iteration-0 carried state only.

**ID:** IPR-03-A-F9  
**Severity:** Advisory  
**Statement:** Packaging enumerates calibration chunks and forbids sealed-test paths, which addresses the relative-dose integrity lesson.  
**Evidence:** `packaging.py` lists 16 carried-state chunks and excludes `test_sealed`. Prompt texts remain payload-supplied from development records.  
**Scientific consequences:** A later launch still has to bind those texts and durable supervision; that is implementation, not a new scientific prerequisite.  
**Remediation:** Keep the checklist; add evaluation prompt texts hashes to the launch payload contract.  
**Acceptance:** Launch payload authenticates the 24 locked record IDs and text hashes without opening sealed test.

### A.5 Alternative explanations

If the pilot later shows routing change, the strongest competing explanations already visible in this design are: generic residual-stream sensitivity rather than desperation-specific routing; lexical or topic structure in the desperation prompts; clamp of a wider window than the measured 8–10 layers; and H3 readout movement along a probe that is related to, but not identical with, the intervention direction. The current locks do not yet exclude the clamp-window and readout-coordinate alternatives.

### A.6 Unverified or inaccessible evidence

- Live Path-C fidelity on the 24 validation carried states: not run.
- Validation narratives: not opened.
- Sealed-test data: not opened.
- Actual Modal runtime of A–D packs under the proposed 1200 s timeout: not measured.

### A.7 Evaluation of the eight requested questions

1. **Removing P2-F1 as an exploratory prerequisite:** Scientifically justifiable after F1 is corrected. T008 already demonstrated that the A–D pipeline can detect a known router-logit effect. Another standalone expert-targeted campaign is not indispensable for an exploratory pilot. Historical P2-F1 FAIL records must remain failures, not be rewritten as H1 results.
2. **Sampling, dose, controls, desperation-only prompts:** Sampling is outcome-independent. Four draws preserve all required families and cannot support confirmatory ensemble inference. Desperation-only prompts are acceptable for a restricted exploratory pilot if claim limits are locked.
3. **H1–H3 estimands:** A–D definitions are the right estimands. They are not yet operationally locked because clamp window, identity checks, F-N3 metrics, and evaluation-state fidelity are incomplete.
4. **Independent H3 readout:** Scoring is independent and correctly standardized. Distinctness must be recomputed in activation space. After conversion, the readout remains distinct.
5. **Numerical fidelity and matched controls:** Calibration CPU checks are encouraging and the dose is large enough that 0.95 failure is unlikely, but P2-F2 must be verified on the actual evaluation states with locked realized-norm matching.
6. **12 topics and 4 draws:** Adequate for exploratory variance estimation if the estimator is locked and claims stay exploratory. Inadequate for confirmatory H1.
7. **Forward counts, baseline reuse, timeout, `$4`:** Baseline reuse is correctly assumed. The 3,640-forward scientific count is coherent. Identity checks, timeout margin, and the `$4` reservation rule are not yet closed.
8. **Historical accuracy:** Prospective FAIL numerical and relative-dose FAIL integrity are preserved. The P2-F1/H1 conflation is not historically accurate.

### A.8 Mandatory corrections, consolidated

1. Separate historical P2-F1 from confirmatory H1/F-N2 and from exploratory control reporting; version an exploratory exception without rewriting the F-N2 lock.
2. Convert probe coefficients to activation space with `coef / scale` before locking readout distinctness.
3. Require live P2-F2 and realized-norm matching on each evaluation state’s actual carried vector, using the existing matcher and a locked tolerance.
4. Lock clamp/replay to layers 8–10, `indices_and_weights`; pass that window into the adapter; archive override sites; preregister F-N3 metrics before T016; budget clamp-to-self and replay-to-self.
5. Lock the exploratory 12-topic / 4-draw estimator and claim boundary.
6. Recost identity and fidelity forwards; restore timeout/reservation margin; keep `$4` unauthorized until that recost.
7. Disclose desperation-only generalization limits, dose versus desperation-only SD, and iteration-0 representation limits.

Optional, not required for this review: more topics, mixed categories, more doses, or larger ensembles.

### A.9 Final verdict

**FAIL — REMEDIATION REQUIRED**

The amendment’s scientific direction is acceptable: exploratory causal measurement can proceed later without another standalone P2-F1 campaign. The current commit is not yet an interpretable locked protocol. The mandatory corrections above are preregistration and execution-contract repairs. They are not a demand for a new positive-control experiment.

IPR-03 remains uncleared. T013 remains unauthorized. No paid execution is authorized.
