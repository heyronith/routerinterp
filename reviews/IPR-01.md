# IPR-01 independent research foundation review: routerinterp

Dec 13, 2026 · @Ronny

Section A of `reviews/REVIEW_TEMPLATE.md`, revised against the repository at commit `9395445`. It replaces the preliminary report, which was written without repository access.

## A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IPR-01 |
| Phase | Phase 1, Foundation (T001, T002, T002-A, T003 with R1–R3, T004) |
| Reviewer identity or model identifier | Claude (Anthropic), model `claude-opus-5-5`, external reviewer, read-only |
| Review date | 2026-12-13 |
| Exact reviewed commit SHA | `9395445daed6a7f2cad2db6e267cceaac202e9df` (tip of `origin/main` when cloned; detached checkout, clean working tree) |
| Supersedes | Preliminary IPR-01 report, verdict INSUFFICIENT EVIDENCE, written without repository access |

## A.2 Evidence inspected

| Item | Location / citation | Status |
| --- | --- | --- |
| Protocol, roadmap, agent rules, changelog | `RESEARCH_PROTOCOL.md`, `ROADMAP.md`, `AGENTS.md`, `README.md`, `CHANGELOG.md` | verified (read in full) |
| Dataset specification and config | `data/DATASET_SPEC.md`, `configs/dataset.toml`, `literature/DATASET_SOURCES.md` | verified (read in full) |
| Review governance | `reviews/REVIEWER_BRIEF.md`, `reviews/REVIEW_TEMPLATE.md` | verified |
| Task records | `tasks/T001`–`T004` incl. `T002-A`, `T003-R1`–`R3` | verified (T004 in full; others for scope and approval status) |
| Research logs | `research_log/` (9 files) | verified (T004 entry in full) |
| Execution infrastructure | `src/routerinterp/execution/`, `modal_jobs/app.py`, `configs/compute.toml`, `configs/authorizations.toml` | verified (read selectively) |
| Scientific packages | `models/`, `instrumentation/`, `representations/`, `interventions/`, `analysis/` | verified: docstring placeholders only, as expected at Phase 1 |
| Tests and lint | `tests/` (7 modules) | verified by local re-run at this commit: Ruff clean, 58 passed (Python 3.13.18; CI pins 3.11) |
| CI | `.github/workflows/ci.yml` | config verified; run logs inaccessible (GitHub API returned 403 in this session) |
| Commit history | 8 commits, `eb7718b` to `9395445` | verified |
| Source dataset | [ryancodrai/emotion-probes](https://huggingface.co/datasets/ryancodrai/emotion-probes) card; revision `720f2eb` | verified: licence `cc-by-4.0`, generation prompts, both in-scope files exist at the pinned revision with matching sizes. LFS hashes and rows not verified (no download) |
| Main model and code | [IFM/LoopedLM-P1-moe-huginn-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-huginn-500b) config; [ifm-ai/xllm-loop](https://github.com/ifm-ai/xllm-loop) `755c7b3` (`Huginn.forward`, `InputInjection`, `TopKRouting`) | verified (code re-checked in this pass) |
| Primary literature | [Haj Ahmed & Bandarkar 2026](https://arxiv.org/abs/2612.12529); [Athmaram et al. 2026](https://arxiv.org/abs/2611.22120); [Sofroniew et al. 2026](https://transformer-circuits.pub/2026/emotions/index.html); [Sun et al. 2026](https://arxiv.org/abs/2604.03147); [Ye et al. 2026](https://arxiv.org/abs/2604.17837); [LoopTitan](https://arxiv.org/abs/2611.34821); [Marbut & Wheeler 2026](https://arxiv.org/html/2606.04160) | verified (Marbut & Wheeler: abstract only) |
| Research-lead audit of T004 | not in the repository | inaccessible |

## A.3 Executive assessment

**Verdict: FAIL — REMEDIATION REQUIRED.** There are no Critical findings. Six Major findings remain, and each needs only documentation changes at $0. Phase 2 should not start until they are resolved and independently verified.

**Strengths.** Governance, provenance and dataset hygiene are good. The budget and manifest code fails closed and its tests pass. The dataset is pinned to an immutable revision, with licence and attribution. Splits are grouped by topic, the test set is sealed, and routing-based item selection is forbidden. The protocol already requires single-shot interventions, a broad control list, and separate handling of index and weight clamping.

**Main problem.** The hypotheses do not yet state what a failure would look like.

- **H1 can be confirmed by any perturbation.** In a weight-shared loop, any residual perturbation moves later routers. Size-matched noise does so in 47–97% of cases ([Haj Ahmed & Bandarkar](https://arxiv.org/abs/2612.12529)).
- **H3 counts every outcome as support.** Reinforce, suppress and stabilize all confirm it. In MoE-Huginn, input injection shrinks a single-shot perturbation on every iteration, so suppression is the null expectation.
- **Controls have no decision rule.** The protocol lists the right controls (§8), but no hypothesis says it must beat them.

**Other blockers.**

- Conditions A–D have no estimands.
- Calmness has no discriminant from the same valence–arousal quadrant.
- Three control constructs named in §3 have no data.
- The pilot model is small (about 408M parameters), unlikely to carry these constructs, and architecturally unlike the main model.

**Novelty is unchanged.** No paper found tests the affect → routing → affect loop in a looped MoE. The contribution stands only if the project can show specificity beyond generic router sensitivity, which is what F1 asks for.

## A.4 Findings

Of the 13 preliminary findings, 2 are addressed, 7 are partially addressed, 1 is not addressed, 1 is downgraded to advisory and 2 are withdrawn. Three findings are new.

| Preliminary | Topic | Status at `9395445` | Repository evidence | Now |
| --- | --- | --- | --- | --- |
| C1 | Repository inaccessible | **Withdrawn** (resolved) | Commit cloned and verified | — |
| C2 | H1 confirmable by any perturbation | **Partially addressed** | §8 lists norm-matched random, semantic and logit-matched controls; §2 and §10 still accept any routing change as support | F1, Major (was Critical) |
| C3 | Re-injection and decay make suppression the default | **Partially addressed** | §8 names “input reinjection”; intervention site and null trajectory deferred (§12) | F2, Major (was Critical) |
| M1 | A–D does not identify affect-specific mediation | **Partially addressed** | §7 requires single-shot interventions and separating index from weight clamping; no estimands, no control-matched mediation | F3, Major |
| M2 | H3 cannot fail; circular readout | **Partially addressed** | §9 and §5 require independent measurement; H3 still accepts all three directions | F4, Major |
| M3 | Construct validity | **Partially addressed**, with new gaps | DATASET\_SPEC §2 and §4: lexical, topic, length and perspective checks; negative-affect discriminants only | F5, Major |
| M4 | Instrumentation hazards | **Withdrawn** from IPR-01 | Phase 2 scope (T006–T008); hardware part moved to F6, the rest carried to IPR-02 as advisory | F12 |
| M5 | Pilot model uninformative | **Not addressed** | §3 keeps Lee et al. as pilot; T017 go/no-go runs on it | F6, Major |
| M6 | Power | **Partially addressed** | §4 and §9 call counts feasibility estimates and lock power after the pilot; the test set is capped at 20 topics | F7, Minor (was Major) |
| m1 | Provenance and licence | **Addressed** | Pinned revision, LFS hashes, DOI, CC BY 4.0, attribution (DATASET\_SPEC §1) | — |
| m2 | Leakage | **Addressed** | Topic-grouped 60/20/20, near-duplicate filter, sealed test (§3, §4, §6) | — |
| m3 | QC and label validity | **Partially addressed** | 5% discovery spot-check; no agreement threshold; test labels never checked | F8, Minor |
| m4 | Name collision with RouterInterp | **Not addressed** | Package and repository still `routerinterp` | F12, Advisory (was Minor) |
| — | Only recurrent-core layers can feed back | **Newly identified** | xllm-loop `Huginn.forward` | F9, Minor |
| — | Gate-status records inconsistent | **Newly identified** | Protocol header, ROADMAP, DATASET\_SPEC §8 | F10, Minor |
| — | No related-work record | **Newly identified** | `literature/` holds dataset sources only | F11, Minor |

Preliminary advisories: the router-visibility screen (T012, §8) and the run manifest (`AGENTS.md`, `provenance.py`, tests) are addressed. A pre-registration lock (§9) is addressed in principle. Matched control architectures (§8, “where feasible”) are partially addressed. Gate mass moved is folded into F1.

### Major findings

#### IPR-01-F1 · Major · H1 has no specificity criterion (C2, partially addressed)

- **Statement:** H1 and §10 count any intervention-induced change in later-iteration routing as support. The §8 controls appear nowhere in the decision rule.
- **Evidence:**
  - `RESEARCH_PROTOCOL.md` §2 (H1) and §10: “validated representation without routing effects” is the only outcome against H1. §9 lists metrics but no thresholds.
  - In MoE-Huginn, the state leaving layer 19 on iteration *t* enters layer 8 on *t*+1 (xllm-loop `_recur`), so any residual change reaches those routers.
  - Size-matched random noise changes at least one downstream router in 47–97% of cases ([Haj Ahmed & Bandarkar](https://arxiv.org/abs/2612.12529)).
- **Scientific consequences:** H1 will almost certainly be “supported”, and that support says nothing specific about affect.
- **Remediation:**
  - Restate H1 as a specificity claim. At matched, natural-range strength, affect directions must move later-iteration routing more than three baselines: size-matched random directions, non-affective semantic directions, and discriminant affect directions.
  - Scale strength in units of natural variation, such as the standard deviation of the direction’s projection over discovery narratives. Include sign reversal.
  - Make gate mass moved (or routing-weight divergence) the primary metric and flip rate secondary.
- **Measurable acceptance criteria:**
  - §2 and §10 say H1 fails if the affect effect lies within a pre-set equivalence bound of the random-direction null (TOST) at every strength in the natural range.
  - The number of random draws and the strength grid are written down.

#### IPR-01-F2 · Major · Input re-injection sets the null trajectory, and the intervention site is open (C3, partially addressed)

- **Statement:** The protocol names neither the intervention site nor the trajectory a perturbation follows without routing feedback.
- **Evidence:**
  - §7 asks for intervention locations to be specified, and §12 defers them. §8 lists input reinjection only as a control topic.
  - xllm-loop `InputInjection` applies h ← exp(−dt·a)·h + dt·(W·e) on every iteration, where e is the unchanged prelude output.
  - A single-shot change to h therefore shrinks each iteration. A change to e recurs on every iteration by construction.
- **Scientific consequences:**
  - Injection dynamics alone predict “suppression” or “stabilization”.
  - Intervening on e creates the forced persistence that §7 forbids reading as feedback.
- **Remediation:**
  - Fix the site as the carried state h, at a named layer and iteration.
  - Judge H3 on the routing-mediated component (B−C), never on B’s raw trajectory. Condition C supplies the no-routing-feedback trajectory.
  - Add two diagnostics: the analytic decay implied by the trained `A_log` and `dt_bias`, and an arm with the affect direction projected out of e.
  - For T021, name one injection comparison: moe-middle against moe-middle-input-injection, or moe-ouro-500b.
- **Measurable acceptance criteria:**
  - The protocol states the site and the B−C rule.
  - The T007 scope records the injection term per iteration.
  - One injection-ablated comparison is named.

#### IPR-01-F3 · Major · Conditions A–D lack estimands and a control-matched mediation test (M1, partially addressed)

- **Statement:** The four conditions are defined, but these are not:
  - the quantities computed from them
  - the clamp mode and scope
  - the baseline against which mediation is judged
- **Evidence:**
  - §7 and §9 cover “route-freezing attenuation and route-replay effects”; §12 leaves the clamp mode open.
  - Freezing downstream routers removes 31–44% of the damage from random early misroutes (Haj Ahmed & Bandarkar), so some mediated share is expected for any perturbation.
  - The Huginn router scores with a sigmoid, takes the top 2 and renormalises their weights (`TopKRouting`). If only indices are clamped, the intervention still leaks through the recomputed weights.
- **Scientific consequences:** A non-zero mediated share will look like H2 support even when random directions show the same share.
- **Remediation:**
  - Define the estimands:
    - total effect: B−A
    - direct effect: C−A
    - mediated effect: B−C
    - replay effect: D−A
    - interaction: (B−C)−(D−A)
  - Compute every estimand for each control direction as well. H2 holds only if the affect mediated share exceeds the control distribution.
  - In the primary analysis, clamp both indices and weights; clamp indices only as a sensitivity check.
  - Set the primary clamp scope to recurrent-core routers after the intervention, with all later routers as a secondary scope.
  - Add a no-op freeze check: A clamped to its own routes must reproduce A within a stated tolerance.
- **Measurable acceptance criteria:**
  - The protocol states the estimands, the primary clamp mode and scope, and the H2 decision rule.
  - Exact windows may stay open until T006.

#### IPR-01-F4 · Major · H3 cannot fail as written, and its readout may be circular (M2, partially addressed)

- **Statement:** H3 counts reinforcement, suppression and stabilization as support. Only “no change” contradicts it, and in a deterministic loop any routing change alters later states.
- **Evidence:**
  - `RESEARCH_PROTOCOL.md` §2 (H3) and §10 (fourth bullet).
  - §9 says “independently measured representation trajectories”, but does not require the readout to differ from the intervention vector.
- **Scientific consequences:**
  - H3 is unfalsifiable as written.
  - If the readout direction equals the intervention vector, the measurement tracks the injected vector’s own decay.
- **Remediation:**
  - Pre-declare a directional H3. For example, for reinforcement: the routing-mediated component (B−C) of the affect readout has the intervention’s sign and exceeds the control distribution.
  - Either pre-declare suppression and stabilization as separate alternatives with their own thresholds, or list them as outcomes against the feedback claim.
  - Build the readout from a probe trained by a different method on discovery data. Score it on the component orthogonal to the injected vector, and add one behavioural readout from the DATASET\_SPEC §5 diagnostics.
- **Measurable acceptance criteria:**
  - H3 states a direction, an equivalence bound and the readout.
  - §10 lists which outcomes count against H3.

#### IPR-01-F5 · Major · Discriminant coverage is one-sided, and three §3 controls have no data (M3, partially addressed; parts new)

- **Statement:** Coverage is uneven in three ways:
  - Desperation has three discriminants in its own valence–arousal quadrant; calmness has none.
  - Three control constructs named in the protocol have no data.
  - Neutral rows differ from affect rows in how they were generated.
- **Evidence:**
  - DATASET\_SPEC §2: frustration, anxiety and fear are all negative and high-arousal; calm is contrasted only with neutral.
  - The source lists relaxed, peaceful, serene, “at ease” and content, none of which is used as a control.
  - Protocol §3 names uncertainty, task difficulty and ordinary semantic concepts as controls; neither DATASET\_SPEC nor `dataset.toml` gives a source for them.
  - The source card shows neutral stories were written under a different system prompt and were intended for PCA confound removal.
  - Emotion vectors are organised by a 2D valence–arousal subspace ([Sun et al.](https://arxiv.org/abs/2604.03147)).
- **Scientific consequences:**
  - A “calmness” direction cannot be told apart from generic low arousal or positive valence.
  - The §8 semantic-direction control has no data.
  - Affect-versus-neutral contrasts mix affect with prompt style.
  - If the same neutral rows both de-noise the directions and serve as a control, the control is circular.
- **Remediation:**
  - Add at least one positive low-arousal discriminant (for example relaxed or peaceful) with the same design: 2 rows per topic, 200 in total.
  - Name sources for uncertainty, task difficulty and semantic controls, or remove them from §3 by a written amendment.
  - Keep the neutral rows used for de-noising disjoint from the neutral control rows.
  - Report each direction’s share in a valence–arousal subspace.
- **Measurable acceptance criteria:**
  - DATASET\_SPEC and `dataset.toml` are amended, with the topic-intersection rule covering the new category.
  - Protocol §3 and DATASET\_SPEC agree.

#### IPR-01-F6 · Major · The go/no-go pilot is a poor proxy, and the compute policy lacks the main model’s hardware (M5 not addressed; hardware part of M4)

- **Statement:** The pilot that decides go/no-go is unlikely to carry these constructs, and its architecture differs from the main model’s.
- **Evidence:**
  - Protocol §3 and §12; ROADMAP T005 (pilot integration) and T017 (pilot go/no-go).
  - The largest Lee et al. checkpoint has about 408M parameters, trained on 10B tokens of FineWeb-Edu with the GPT-2 tokenizer (verified in the preliminary pass).
  - IFM publishes moe-huginn-336b, an earlier checkpoint of the main model’s training run.
  - The main model card reports validation on H200 with FlashAttention 3. `configs/compute.toml` prices only L4, T4, A10 and L40S.
- **Scientific consequences:**
  - A pilot failure at representation validity would count as a “feasibility limitation” (§10) and could stop or misdirect the project.
  - Instrumentation built in T005–T008 for another codebase may not transfer to xllm’s fused blocks.
- **Remediation:** Choose one:
  - Make an IFM checkpoint the go/no-go pilot and keep Lee et al. for tooling only.
  - Pre-register a representation-validity criterion that Lee et al. must pass before T013.

  Also add a GPU compatible with the main model’s attention backend to the compute policy, or document a non-FA3 backend and its output-equivalence check.
- **Measurable acceptance criteria:**
  - §3 names the go/no-go checkpoint and its revision.
  - `compute.toml` prices a compatible GPU, or the backend is documented.
  - The pilot cost estimate is recomputed.

### Minor and advisory findings

None of these blocks Phase 2 alone. Each should be resolved by the task named in its acceptance criterion.

| ID · Severity | Statement and evidence | Scientific consequence | Remediation | Measurable acceptance criteria |
| --- | --- | --- | --- | --- |
| F7 · Minor (M6, partially addressed) | The test split has 20 topics × 2 stories per category, so 40 per category (DATASET\_SPEC §3). The source has 12 stories per topic–emotion cell, and §9 clusters by topic. A paired test at dz = 0.3 and α = .05/6 needs about 139 units. | Confirmatory tests may be underpowered, and the cap is set by topics, not stories. | Before endpoints are locked, run a power analysis with the topic design effect. Allow up to 12 stories per cell in the test split. | Power analysis committed, stating the design effect and the maximum achievable n |
| F8 · Minor (m3, partially addressed) | The human spot-check covers 5% of discovery rows (about 6 per category), with “two reviewers when available”, no agreement threshold, and no check of validation or test labels (DATASET\_SPEC §4). | Label error in the held-out data goes unmeasured. | Run a stratified label check across all partitions, blind to model outputs, with at least 2 raters. | Threshold stated (e.g. Krippendorff’s α ≥ 0.67), with per-partition counts |
| F9 · Minor (new) | In MoE-Huginn, layers 0–7 run once, layers 8–19 loop 8 times, and layers 20–27 run once (`Huginn.forward`). Only 12 of 28 routed layers can receive cross-iteration input. | “Later layers” and “earlier-layer routing” must both fall inside layers 8–19. An affect signal formed in the coda cannot feed back. | Restate the research question’s locus for each architecture in T006. | T006 map lists the routers that can receive cross-iteration input |
| F10 · Minor (new) | The protocol header calls T002-A “pending independent audit”, but ROADMAP marks it approved. T004 is “pending independent audit”, yet ROADMAP and DATASET\_SPEC §8 schedule IPR-01 after T004 approval. | This review covers a specification that is formally still a proposal. Any T004 change needs re-review. | Record the T004 audit outcome and fix the protocol header. | Status matches across `RESEARCH_PROTOCOL.md`, `ROADMAP.md`, `README.md` and DATASET\_SPEC |
| F11 · Minor (new) | `literature/` holds only `DATASET_SOURCES.md`, yet the IPR-01 focus includes novelty. | The novelty claim and the closest prior art are not in the project record. | Add `literature/RELATED_WORK.md` covering Haj Ahmed & Bandarkar, Athmaram et al., Sofroniew et al., Ye et al., LoopTitan and Lasy et al., with a one-sentence delta for each. | Each entry cites the paper and says what it leaves untested |

**F12 · Advisory.**

- **Name collision (m4).** Rename before public release to avoid confusion with RouterInterp ([Lasy et al., ICML 2026](https://proceedings.mlr.press/v306/lasy26a.html)).
- **Carried to IPR-02 (from M4).**
  - xllm’s `_hashed_normal_state` makes the initial recurrent state depend on batch row, so conditions A–D must place each prompt at the same row (or use batch size 1).
  - Router logits are computed in bf16, so measure a flip floor from repeated identical runs.
  - Validate fused-block routing hooks against unfused outputs.
- **Matched controls.** Name them now in §8: dense-huginn-500b, moe-ouro-500b, and moe-ff112-500b as a depth-matched non-looped control (see [LoopTitan](https://arxiv.org/abs/2611.34821)).
- **Pre-registration.** Lock confirmatory endpoints as a tagged commit before the test split is unsealed.

## A.5 Alternative explanations

**Strongest competing explanation: generic perturbation propagation in a weight-shared loop, shaped by input injection.**

- Any direction of matched norm moves later routers.
- Injection then shrinks the perturbation on every iteration.
- Freezing routers removes a roughly fixed share of any perturbation’s effect.

On this account, affect directions differ from random ones only in norm, or in which experts happen to sit near a top-2 boundary. B−C would then carry no affect-specific content. The account predicts that every affect estimand falls inside the random-direction distribution. F1 and F3 are what would test it.

| Competing explanation | What it predicts | Discriminating test | Protocol coverage |
| --- | --- | --- | --- |
| Generic propagation (above) | Affect estimands inside the size-matched random null | Control-matched decision rules for H1 and H2 | Partial: controls listed, no rule (F1, F3) |
| Bottom-up re-injection: affect cues in the prelude output e re-enter every iteration | Persistence even with routers frozen or with no intervention on h | Intervention on h only, judged on B−C; arm with the affect direction projected out of e | Partial (F2) |
| Attention pathway: the perturbation reaches other positions within the next iteration | Large direct effect (C−A), small mediated effect (B−C). MoE refusal steering works largely apart from routing ([Marbut & Wheeler](https://arxiv.org/html/2606.04160)) | Estimands; interventions restricted to single positions | Named in §8, not operationalised |
| Valence, arousal or lexical axis rather than a specific affect | Same effect for any direction in the same quadrant | Same-quadrant discriminants; valence–arousal share | Partial (F5) |
| Off-distribution magnitude | Effects appear only above natural activation range | Strength grid scaled to natural variation | Partial: “multiple strengths” only (F1) |
| Numerical artefacts: bf16 near-tie flips, batch-row-dependent initial state | Flips in repeated identical runs | Flip floor; fixed batch row | Not covered; IPR-02 (F12) |
| Generator style: one generator, a different prompt for neutral rows | Affect-vs-neutral effects that vanish between affect categories | Affect-vs-affect contrasts; a small held-out set from another source | Partial (F5) |

**Value if the hypothesis is rejected.** The value is high if the rules above are in place first. A pre-registered result that affect directions do not beat matched nulls would calibrate routing-steering claims for looped MoEs. Add a positive control showing that the B−C pipeline can detect a real routing-mediated effect. One option is a router-logit bias along a known format path, which shifts outputs strongly in standard MoEs ([Athmaram et al.](https://arxiv.org/abs/2611.22120)).

## A.6 Unverified or inaccessible evidence

- **CI run logs:** inaccessible. The GitHub Actions API returned 403 in this session. Lint and tests were re-run locally instead: Ruff was clean and 58 tests passed, on Python 3.13.18 rather than CI’s 3.11.
- **Research-lead audit of T004:** not in the repository. T004 is still marked “pending independent audit” (F10).
- **Dataset content:** LFS SHA-256 hashes and row-level contents of the two parquet files are not verified. The revision, file paths and sizes match; downloading the data was out of scope.
- **Model weights:** the trained `A_log` and `dt_bias` values were not read, so the actual per-iteration decay rate is unknown.
- **Pilot suitability:** whether Lee et al. checkpoints carry the target constructs is not tested; no forward passes were run.
- **Hardware path:** whether a non-FA3 attention backend reproduces the main model’s outputs is not tested.
- **Literature:** searches ran to 13 Dec 2026. Marbut & Wheeler was read at abstract level only.
- **Earlier pass:** facts carried over from the preliminary pass were verified then and not re-checked. These cover Lee et al. model sizes, the IFM checkpoint family and paper contents.

## A.7 Final verdict

**FAIL — REMEDIATION REQUIRED.** There are no Critical findings. Six Major findings (F1–F6) must be resolved and verified before progression under §13. All six can be fixed with protocol and specification amendments at $0.

**Phase 2 should not proceed yet.**

- F6 matters most, because it chooses the model that Phase 2 will instrument.
- F1–F4 fix what T007 must record: gate weights, the injection term, per-iteration states and null draws.
- Once these amendments land, a focused review of the diff is enough to clear the gate.

Re-review checklist:

- [ ] F1: H1 states a specificity rule, with a TOST bound, the number of random draws and a natural-range strength grid
- [ ] F2: the intervention site is h, the B−C rule is stated, injection diagnostics are defined and one injection comparison is named
- [ ] F3: the estimands, primary clamp mode and scope, H2 decision rule and no-op freeze check are stated
- [ ] F4: H3 is directional, with a defined readout and the outcomes that count against it listed in §10
- [ ] F5: a positive low-arousal discriminant is added, the §3 controls have sources (or are removed), and the two sets of neutral rows are disjoint
- [ ] F6: the go/no-go checkpoint and its revision are named, and a compatible GPU or attention backend is documented
- [ ] F10: the T004 audit outcome is recorded


---

## Section B — Research team (do not edit Section A)

### B.1 Research-lead response

Detailed responses: `reviews/IPR-01-RESPONSE.md`. Design review (verbatim): `reviews/IPR-01-DESIGN.md`. Final gate re-review (verbatim): `reviews/IPR-01-FINAL.md`.

External re-review at `308b13fd0039367561d3b571fc5e0687851dec4c`: **PASS WITH NON-BLOCKING RECOMMENDATIONS.** Research lead accepts that verdict and clears IPR-01.

| Finding | Disposition | Remediation |
| --- | --- | --- |
| F1–F4 (Major) | Accept; remediated | IPR-01-R1 **approved** `65128471ce3db000c62d80b0a96c0c4ac807c3fd` |
| F5, F7, F8 (Major/Minor) | Accept; remediated | IPR-01-R2 **approved** `09104ba71628929a172ef29cd52d6ecb5dfb82b9` |
| F6, F9-docs, F11, F12 (Major/Minor/Adv.) | Accept; remediated | IPR-01-R3 **approved** `308b13fd0039367561d3b571fc5e0687851dec4c` |
| F9 empirics | Accept; deferred appropriately | T006 map; T011 decodability gate |
| F-N1 (Minor) | Accept; corrected | `literature/RELATED_WORK.md` §3; note below |
| F-N2 (Minor) | Accept; recorded with deadline | Before **T013** |
| F-N3 (Minor) | Accept; recorded with deadline | Before **T016** and T017 lock |
| F-N4 (Minor) | Accept; resolved now | T017 locks; IPR-04 reviews lock; test opens only in **T020** |
| F-N5 (Advisory) | Accept; resolved now | Status records aligned; Phase 1 complete |
| F-N6 (Advisory) | Accept; partial now + deadline | V–A source / Ye / H200 improved; remainder before **T010** |

**F-N1 citation correction.** Haj Ahmed & Bandarkar (arXiv:2612.12529) study **standard non-recurrent** MoEs (OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite). The 47–97% router-change figure is for size-matched **random noise**; the 31–44% attenuation figure is for freezing after early random **misroutes**. Extension to Huginn’s looped / coarse routing is a **project inference**, not a finding of that paper. Original Section A wording that suggested loop results is **preserved unchanged**; the correction lives here and in `RELATED_WORK.md`.

Original Section A verdict **FAIL — REMEDIATION REQUIRED** remains on record for the foundation review at `9395445`.

### B.2 Remediation evidence and verification status

| Finding ID | Remediation commit / evidence | Independently verified? | Status |
| --- | --- | --- | --- |
| IPR-01-F1–F4 | R1 `6512847…` | yes (R1 approval + final re-review) | resolved |
| IPR-01-F5, F7, F8 | R2 `09104ba…` | yes (R2 approval + final re-review) | resolved |
| IPR-01-F6, F9-docs, F11, F12 | R3 `308b13f…` | yes (R3 approval + final re-review) | resolved |
| IPR-01-F9 empirics | T006 / T011 | not required at this gate | deferred (non-blocking) |
| IPR-01-F-N1 | Gate-clearance commit; `RELATED_WORK.md` | yes (this record) | resolved |
| IPR-01-F-N2 | Recorded; due before T013 | no | open (non-blocking) |
| IPR-01-F-N3 | Recorded; due before T016 / T017 lock | no | open (non-blocking) |
| IPR-01-F-N4 | ROADMAP / protocol sequencing | yes (this record) | resolved |
| IPR-01-F-N5 | Status alignment this commit | yes (this record) | resolved |
| IPR-01-F-N6 | Partial (NRC VAD named; Ye/H200 improved); due before T010 | partial | open (non-blocking) |

### B.3 Final gate decision

| Field | Value |
| --- | --- |
| Decision | **CLEARED** |
| Decision date | 2026-12-13 |
| Reviewed commit | `308b13fd0039367561d3b571fc5e0687851dec4c` |
| External verdict | PASS WITH NON-BLOCKING RECOMMENDATIONS (`reviews/IPR-01-FINAL.md`) |
| Decided by | Research lead recommendation; user retains final authority |
| Phase 1 | **Complete** |
| Phase 2 | May begin only when the research lead separately authorizes T005 (and any spend). Production authorizations remain empty; authorized budget remains $0 until then. |
| Notes | Non-blocking F-N2, F-N3, F-N6 remain with task deadlines. Do not begin T005 in this clearance commit. |
