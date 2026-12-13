# IPR-01 final gate re-review: routerinterp

Dec 13, 2026 · @Ronny

**Verdict: PASS WITH NON-BLOCKING RECOMMENDATIONS.** No Critical or Major finding remains unresolved. Phase 2 (T005–T008) may proceed, subject to the user’s separate authorization of the task and any spend.

Six non-blocking items remain. Each carries an acceptance criterion and a deadline tied to a later task. One is a citation correction: Haj Ahmed & Bandarkar studied standard, non-looped MoE models, not weight-shared loops.

Section A follows `reviews/REVIEW_TEMPLATE.md`.

## A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IPR-01 (final gate re-review) |
| Phase | Phase 1, Foundation, after remediations IPR-01-R1 to R3 |
| Reviewer identity or model identifier | Claude (Anthropic), model `claude-opus-5-5`, external reviewer, read-only |
| Review date | 2026-12-13 |
| Exact reviewed commit SHA | `308b13fd0039367561d3b571fc5e0687851dec4c` (tip of `origin/main` when fetched; detached checkout, clean working tree) |
| Original reviewed commit | `9395445daed6a7f2cad2db6e267cceaac202e9df` (verdict FAIL — REMEDIATION REQUIRED, preserved in `reviews/IPR-01.md`) |
| Remediation commits | R1 `6512847`, R2 `09104ba`, R3 `308b13f` (linear history from `9395445`) |

## A.2 Evidence inspected

| Item | Location / citation | Status |
| --- | --- | --- |
| Protocol | `RESEARCH_PROTOCOL.md` | verified (read in full) |
| Causal estimands | `docs/CAUSAL_ESTIMAND_SPEC.md` | verified (read in full) |
| Dataset | `data/DATASET_SPEC.md`, `configs/dataset.toml` | verified (read in full) |
| Model | `docs/MODEL_SPEC.md`, `configs/model.toml` | verified (read in full) |
| Compute | `docs/COMPUTE_FEASIBILITY.md`, `configs/compute.toml`, `configs/authorizations.toml` | verified; approvals still empty |
| Related work | `literature/RELATED_WORK.md` | verified; citations checked against primary sources (see F-N1) |
| Roadmap | `ROADMAP.md` | verified |
| Review records | `reviews/IPR-01.md` (Section A spot-checked against the original; Section B read), `reviews/IPR-01-DESIGN.md`, `reviews/IPR-01-RESPONSE.md` | verified |
| Diffs | `git diff 9395445 308b13f`: 27 files, +2,537/−205; no change under `src/`; one test updated | verified |
| Task records and logs | `tasks/IPR-01-R1`–`R3.md`, `research_log/2026-12-13-IPR-01-R1`–`R3.md`, `CHANGELOG.md` | verified (scope) |
| Tests and lint | Local re-run at `308b13f`: Ruff clean, 58 passed (Python 3.13.18; CI pins 3.11) | verified |
| CI run logs | GitHub Actions | inaccessible (API 403 in this session) |
| Model pins | Hub revision `f1321d5…` exists and holds `artifact_manifest.json`; `manifest_sha256`, shard sizes and checkpoint ID match the manifest; xllm-loop `755c7b3` is the current `main` tip | verified (no weights downloaded) |
| Replication candidates | `config.json` of moe-huginn-336b, dense-huginn-500b, moe-middle-500b, moe-middle-input-injection-500b, moe-ff112-500b | verified; values match `MODEL_SPEC.md` §7 |
| Inference path | xllm-loop `native_inference.py`, `transformer.py`, `looped.py`, `moe.py` | verified; matches `MODEL_SPEC.md` §3 |
| Primary literature | [Haj Ahmed & Bandarkar](https://arxiv.org/abs/2612.12529) (full text, pp. 1–2, 6, 9, 31); [Ye et al.](https://arxiv.org/abs/2604.17837) and [Huang et al., IFM Part I](https://arxiv.org/abs/2610.23036) (abstracts) | verified |
| Research-lead audit of R3 | Reported in the request; the repository at `308b13f` still records R3 as “pending audit” | reported |

## A.3 Executive assessment

**The six Major findings are resolved.** Every essential requirement from the design review is now a written, binding principle, tied to a named later task and acceptance gate.

**What changed.**

- **H1 is control-relative.** It must beat isotropic, covariance-shaped, semantic and discriminant controls, and it must show natural correspondence. Generic sensitivity is explicitly insufficient.
- **F2 isolates the carried state.** The intervention site is the end of the recurrent core. Input encoding is identical across A–D, and injection diagnostics run on the injected term.
- **F3 has controlled estimands.** H2 needs both B−C and D−A against controls, with 80% coverage, identity checks and an engineering positive control in T008.
- **H3 is falsifiable.** It rests on an odd/even sign decomposition, equivalence bounds and a fixed test order.
- **F5 closes the construct gaps.** The plan adds a lexical baseline, a feasibility × pressure factorial and `relaxed`.
- **F6 settles the model.** The study now uses Huginn-500B only, pinned by Hub revision, manifest hash and code commit.

**Compute safeguards are intact.** Production approvals are empty, H100 and H200 are priced, and the default spend is still $0.

**Six items remain, none blocking.**

- **Citation accuracy.** Haj Ahmed & Bandarkar are described as studying “weight-shared loops”. The paper studies three standard, fine-grained MoE models. Part of this traces to my own IPR-01 wording.
- **H1 magnitude rule.** It should not require desperation to out-move its discriminants.
- **Replay and H3 sign.** “Replay reproduces relevant aspects” and the sign convention for H3 need operational definitions.
- **Test-set sequencing.** The roadmap leaves ambiguous when the test partition opens.
- **Housekeeping.** Status records lag the R3 audit, and a few attributions are minor.

Each item has a deadline before the task that first depends on it.

## A.4 Findings

Eleven findings are resolved at the level this gate requires, which is binding specification. F7’s power analysis is appropriately deferred to T017. None is unresolved. Empirical work for several findings is deferred to named Phase 2–4 tasks, which is correct for this gate.

| Finding | Original severity | Remediation | Status at `308b13f` | Remaining blocking issue |
| --- | --- | --- | --- | --- |
| F1 Routing specificity | Major | R1 | **Resolved** | None (see F-N2) |
| F2 Re-injection and site | Major | R1 | **Resolved**; site mapping deferred to T006 | None |
| F3 Controlled estimands | Major | R1 | **Resolved** | None (see F-N3) |
| F4 H3 falsifiability | Major | R1 | **Resolved** | None (see F-N3) |
| F5 Construct validity | Major | R2 | **Resolved**; execution deferred to T009–T011 | None |
| F6 Model strategy and provenance | Major | R3 | **Resolved** | None |
| F7 Power and topic cap | Minor | R2 | **Appropriately deferred** to T017 (principles fixed) | None (see F-N4) |
| F8 Human labels | Minor | R2 | **Resolved** (specification); execution deferred to T009 and unfunded | None |
| F9 Recurrent-core scope | Minor | R2 and R3 | **Resolved** in documentation; empirical map **deferred** to T006, decodability gate to T011 | None |
| F10 Governance | Minor | R1–R3 | **Resolved**; records lag the R3 audit | None (see F-N5) |
| F11 Related work | Minor | R3 | **Resolved**, with a citation correction needed | None (see F-N1) |
| F12 Advisories | Advisory | R3 | **Resolved** | None |

### F1–F4: hypotheses and causal identification

**F1 · Control-relative H1 and natural correspondence — resolved.**

- **Remediation and evidence:** protocol §2 (H1), §8 “Scaling and natural range” and §10; `CAUSAL_ESTIMAND_SPEC.md` F1 principles 1–12 and the H1 decision rule. The rule requires four control sets: isotropic, discovery-only covariance-shaped, semantic and discriminant.
- **Scaling and nulls:**
  - primary equal-L2 scaling, with natural-SD scaling as a secondary analysis
  - the bound applied to whole strength levels, with paired ± preserved
  - TVD over the full 25-expert weight vector as the primary metric
  - router-alignment matching kept secondary
  - 32 draws for planning and up to 100 for the H1 sweep, with no per-prompt tail claims
- **Natural correspondence:** made a required condition. Random and discriminant interventions are compared against the same natural target contrast.
- **Falsification:** contradicted or inconclusive outcomes are defined by equivalence to the random null.
- **Remaining:** the H1 rule says the affect effect must exceed “the required control ensembles”. It does not say whether that includes the discriminant directions on magnitude. It should not (F-N2). This is non-blocking because the rule is locked before T013.

**F2 · Isolating carried-state feedback from re-injection — resolved; site verification deferred to T006.**

- **The site:** the end of the recurrent core (layer 19 output) before the next injection, single-shot, with identical input encoding across A–D.
- **The window:** the following iteration’s early core layers (provisionally the first three).
- **Recording:** state before injection, retention factor, injected term and state after injection.
- **Diagnostics:** ‖Dδ‖/‖δ‖ is labelled linear-only. The input-dependence diagnostic estimates the direction in the injected-term space, uses neutral-mean replacement, norm-matched random ablations, KL/loss shift and residual decodability, with LEACE as a fallback.
- **Interpretation:** repeated ablation is a bottom-up dependence test, not feedback. The no-injection pair stays Phase 5.
- **Evidence:** protocol §7 and §8; `CAUSAL_ESTIMAND_SPEC.md` F2 principles 1–12 and the T006/T007 bindings.
- **Verdict:** this meets every essential design requirement. B−C cancels input reconstruction by construction.

**F3 · Controlled estimands and replay validity — resolved.**

- **Estimands:** five difference-scale estimands, explicitly not natural mediation.
- **H2 rule:** both B−C and D−A must exceed matched controls, and replay must reproduce “relevant aspects” of B’s downstream change.
- **Clamping:** indices and weights clamped as primary, indices only as secondary. An 80% coverage threshold applies, with restricted conclusions below it.
- **Engineering checks:** `tokens_per_expert` is recomputed; clamp-to-self and replay-to-self identities are required.
- **Positive control:** a predetermined engineering router-logit intervention in T008, independent of the scientific data.
- **Outcomes:** state divergence, next-token KL and the signed readout.
- **Evidence:** protocol §7, §9, §10; `CAUSAL_ESTIMAND_SPEC.md` F3 and the T007, T008, T015 and T016 bindings.
- **Remaining:** “relevant aspects” has no metric yet (F-N3). It is non-blocking because the metric is needed only by T016–T017.

**F4 · Odd/even decomposition and H3 falsifiability — resolved.**

- **Decomposition:** with M(k) = B(k) − C(k) on an independently fitted discovery-only probe, the odd part \[M(+k) − M(−k)\]/2 classifies reinforcement or suppression. Equivalence to zero counts against directional feedback. The even part is labelled bias and never classified.
- **Testing:** comparison is against controls on the same readout. A two-sided gatekeeper comes before the directional test, with a separate secondary stabilization hypothesis and a 0.1–0.2 SD equivalence bound locked before test access. Outcomes are supported, contradicted or inconclusive.
- **Evidence:** protocol §2, §9, §10; `CAUSAL_ESTIMAND_SPEC.md` F4 principles 1–12.
- **Remaining:** the readout’s sign orientation is implicit (F-N3, non-blocking).

### F5–F12: constructs, model, statistics, governance

**F5 · Construct validity, lexical confounds and factorial controls — resolved; execution deferred to T009–T011.**

- **Categories:** `relaxed` is added as a same-quadrant discriminant, with its own leak list. Neutral validity is extended, the topic intersection is recomputed for seven categories, and partitions are 840/280/280. The calm/relaxed claim narrowing is written down.
- **Neutrals:** a disjoint discovery-only denoising pool of up to 120, with affect-versus-affect contrasts preferred. The generation-prompt confound is documented.
- **Lexical baseline:** discovery-only bag-of-words or TF-IDF, compared on unseen topics, with residualization.
- **Semantic and stylistic directions:** discovery-only topic, perspective and dialogue directions.
- **Factorial controls:** a feasibility × pressure factorial (16 families × 6 cells), with difficulty and uncertainty directions from discovery families only.
- **Entropy:** baseline entropy is recorded as a diagnostic. Post-intervention entropy is excluded as a covariate, which sharpens my design-review wording.
- **Leakage:** cross-category and cross-topic duplicate clustering, with a predetermined conflict rule.
- **Evidence:** `DATASET_SPEC.md` §2, §3.2–§3.4, §4, §5, §8.1; `dataset.toml` `[lexical_baseline]`, `[controls]` and `[supplementary]`; protocol §3–§5.
- **Remaining:** valence–arousal measurement is “required” but no rating source is named (F-N6, advisory, before T010).

**F6 · Huginn-only strategy and provenance — resolved.**

- **Strategy:** Lee et al. is removed. Huginn-500B serves engineering, pilot and confirmatory stages, which are separated by purpose, partitions and locks. 336B is optional robustness only, and a tiny random fixture is allowed.
- **Provenance:** the pins in `MODEL_SPEC.md` §2.1 and `model.toml` `[primary]` match what I verified independently:
  - Hub revision `f1321d5` exists and holds the manifest
  - `manifest_sha256` `9737e916…`
  - `checkpoint_0119210`
  - weight bytes 17,566,534,280
  - code commit `755c7b3`
  - the loader path
- **Inference path:** unfused at inference, with hooked-versus-unhooked equivalence required. Batch size 1 is the reference, and equivalence must be shown before batching. Batch-row dependence of the initial state is recorded.
- **Compute:** H100 is preferred and H200 is the fallback, with the backend fixed within each experiment.
- **Evidence:** protocol §3; `MODEL_SPEC.md` §1–§7; `model.toml`; `COMPUTE_FEASIBILITY.md`; ROADMAP T005, T018 and T019.
- **Hardware attribution:** the IPR-01 report said the model was “validated on H200”. The xllm-loop README says the papers’ experiments ran on H200, and that the release was checked with Python 3.12, PyTorch 2.11.0+cu128 and FlashAttention 3.0.0. `MODEL_SPEC.md` §2.2 can cite the README for the H200 fallback (F-N6).

**F7 · Statistical power and test isolation — appropriately deferred to T017.**

- **Fixed now:** the 100-topic cap, clustered or topic-permutation inference, and no claimed power before a pilot-based analysis.
- **Repartitioning options:** listed, and each requires authorization.
- **Test isolation:** a tagged lock before test access; discovery, validation and test roles enforced; the test split sealed.
- **Evidence:** `DATASET_SPEC.md` §7 and §9; protocol §4 and §9.
- **Remaining:** the roadmap does not say plainly when the test opens (F-N4).

**F8 · Human labels — resolved as specification.**

- **Design:** two blinded raters, at least 210 items across all partitions, seven categories plus blend.
- **Thresholds:** one-versus-rest α ≥ 0.80 and source agreement ≥ 80% for the primary categories; α ≥ 0.67 for the others.
- **Rules:** LLM ratings may supplement but not replace human ones. A failed threshold goes to the research lead.
- **Evidence:** `DATASET_SPEC.md` §6; `dataset.toml` `[human_label_validation]`.
- **Open:** execution is unfunded. That must be settled before T009 completes.

**F9 · Recurrent-core scope — resolved in documentation; empirical work deferred.**

- **Architecture:** the 8/12/8 sandwich and feedback only in layers 8–19 are verified against `Huginn.forward`.
- **Gate:** an end-of-core held-out-topic decodability gate, with a coda-only result treated as infeasible, not falsified.
- **Evidence:** `MODEL_SPEC.md` §3.1; `DATASET_SPEC.md` §8; `CAUSAL_ESTIMAND_SPEC.md` T006 and T011.
- **Deferred:** the empirical router map to T006 and the gate to T011.

**F10 · Governance — resolved.**

- **Records:** T004 approval, R1 and R2 approvals and the roadmap remap are recorded. Section A is preserved verbatim (spot-checked), with responses in Section B and `IPR-01-RESPONSE.md`.
- **Remaining:** R3 is still “pending audit” in the repository, and `DATASET_SPEC.md` §11 still says “F6 remains; R3 not started” (F-N5).

**F11 · Related work — resolved, with corrections.** `literature/RELATED_WORK.md` exists, carries evidence labels and makes a conservative novelty statement. One entry misattributes scope (F-N1) and one is vague (F-N6).

**F12 · Advisories — resolved.** Recorded:

- batch-1 reference and equivalence before batching
- flip floor
- hooked versus unhooked instead of fused versus unfused
- mandatory engineering positive control in T008
- verified control candidates, not authorized automatically
- pre-publication rename

Compute safeguards are preserved:

- `authorizations.toml` approvals are still empty.
- The default authorization is still $0.
- The H100 and H200 prices match Modal’s page.
- The only test change asserts the new planning candidate and prices.
- No code under `src/` changed.

### New findings (all non-blocking)

#### IPR-01-F-N1 · Minor · Haj Ahmed & Bandarkar are described as a study of loops

The research lead’s concern is correct.

- **Statement:** `RELATED_WORK.md` §3 is headed “Router sensitivity in loops” and says “In weight-shared loops, size-matched perturbations frequently move downstream routers.” The paper makes no claim about loops.
- **Evidence:**
  - [Full text](https://arxiv.org/abs/2612.12529), “Do Mixture-of-Experts Transformers Repair Routing Errors?”, studies three standard MoE LLMs: OLMoE-1B-7B, Qwen1.5-MoE and DeepSeek-V2-Lite. They are base models, tested on WikiText-2 contexts of at most 256 tokens.
  - All three are fine-grained (60–64 experts, top-4 to top-8). The authors list routing with fewer, larger experts as open.
  - Random noise of the same size changes at least one downstream router in 47–97% of instances.
  - Freezing downstream routers removes 31–44% of the damage from early random **misroutes**, not from noise.
  - The authors recommend reporting gate mass moved against a size-matched null.
- **Origin:** the conflation is partly mine. IPR-01 §A.3 placed “In a weight-shared loop…” directly before the 47–97% figure. Section A must stay unchanged, so record the correction in Section B.
- **Scientific consequence:** the transfer to Huginn (looped, 25 experts, top-2) is this project’s inference, not an established result. It strengthens rather than weakens the case for project-specific nulls. It should not be cited as prior evidence about loops.
- **Remediation and acceptance criteria:**
  - Rewrite §3’s heading and finding to give the models, both numbers with their correct conditions, and the gate-mass recommendation.
  - Label the extension to loops and coarse routing as an inference.
  - Add a Section B note to `reviews/IPR-01.md` citing this finding.
- **Deadline:** with the gate-clearance record. It costs nothing.

#### Other new findings

| ID · Severity | Statement and evidence | Consequence | Remediation and measurable acceptance | Deadline |
| --- | --- | --- | --- | --- |
| F-N2 · Minor | The H1 rule (`CAUSAL_ESTIMAND_SPEC.md`, F1 decision rule) says the affect effect must exceed “the required control ensembles”. Those include discriminant affective directions. Separately, natural-correspondence contrasts are not tied to the same router window, iteration and token policy as the intervention. | Desperation could fail H1 merely because frustration moves routers as much. That would confuse “specific” with “larger”. | Magnitude superiority is judged against the random ensembles and non-affective semantic directions. Discriminant specificity is judged by natural correspondence and pattern distinctness. Natural contrasts are measured in the intervention’s window, iteration and token policy. | Before T013 |
| F-N3 · Minor | “Replay reproduces relevant aspects” (H2) has no metric. The H3 odd-component sign assumes, but never states, that the readout is positive toward the target affect and that +k means amplification. | Room for post-hoc interpretation of H2 and the H3 direction. | Define the replay metric, for example the projection or correlation of D−A onto B−A for state and readout, compared against controls. State the readout orientation and the meaning of +k in the lock. | Before T016 and the T017 lock |
| F-N4 · Minor | ROADMAP labels T017 “go/no-go … sealed test locked” and T020 “confirmatory … (if not completed under T017 locks)”. It is unclear whether the test split can open before IPR-04. | IPR-04 could be presented with confirmatory results computed before its review of the locks. | The test partition opens only after the tagged lock commit exists and IPR-04 is cleared, in T020. Remove the “if not completed” clause. | Before T017 |
| F-N5 · Advisory | `ROADMAP.md`, protocol header and `IPR-01.md` B.2 still show R3 as “pending audit”. `DATASET_SPEC.md` §11 says “F6 remains; R3 not started”. | Records disagree with the reported R3 audit. | Record the R3 audit commit and this re-review in the gate-decision commit. | With the gate record |
| F-N6 · Advisory | Three smaller records gaps, listed below. | Weaker records. | Fix each as listed below. | Before T010 |

**F-N6 details.**

1. **Valence–arousal source.** Valence–arousal measurement is required, but no rating source is named. NRC VAD v2 is one option.
2. **Ye et al. entry.** `RELATED_WORK.md` §5 describes Ye et al. only vaguely. The paper splits each MoE layer’s state into a control signal that drives routing and an orthogonal content channel the router cannot see. That bears directly on H1: a valid affect representation could sit in the content channel and leave routing untouched.
3. **H200 attribution.** `MODEL_SPEC.md` §2.2 can cite the xllm-loop README for the H200 fallback.

## A.5 Alternative explanations

The strongest competing account is still generic perturbation propagation, shaped by input injection. The amended design now tests it directly through control-relative H1 and H2 rules and the B−C contrast.

Three alternatives remain worth pre-stating, because each predicts a specific pattern the protocol can now detect:

| Alternative | Predicted pattern | How the amended design detects it |
| --- | --- | --- |
| **Affect lives in the router-blind content channel** ([Ye et al.](https://arxiv.org/abs/2604.17837)) | The representation is decodable at the end of the core but H1 is null against controls | H1 is “contradicted” under a valid representation. Report it as evidence about where affect is carried, not as a failed pipeline, once the T008 positive control has passed |
| **Coarse routing behaves differently from the fine-grained models in the literature** | Flip rates and generic cascade shares differ from Haj Ahmed & Bandarkar’s 60–64-expert results | Control ensembles are measured in Huginn itself; no transfer of their numbers is assumed |
| **Synthetic-generator style carries the affect signal** | Probe and routing effects track Gemini-specific phrasing, not affect | The lexical baseline, affect-versus-affect contrasts and the AI-prompt factorial. A held-out set from another generator remains optional |

## A.6 Unverified or inaccessible evidence

- **CI run logs:** inaccessible (GitHub API 403). Lint and tests were re-run locally instead: Ruff clean, 58 passed.
- **Research-lead audits:** R3’s audit is reported in the request but not recorded in the repository at `308b13f`. The R1 and R2 audits are recorded.
- **Weights:** shard SHA-256 hashes and the trained `A_log` and `dt_bias` values were not checked; no download was authorized. Sizes, manifest hash and revision existence were verified.
- **Hub revision metadata:** the commit message and date for `f1321d5` given in `MODEL_SPEC.md` are as reported. I verified only that the revision exists and holds the manifest.
- **FA3 on H100:** compatibility is untested and deferred to T005.
- **Literature not re-read in this pass:** LoopTitan, Lasy et al., Sofroniew et al., Sun et al. and Marbut & Wheeler. Their `RELATED_WORK.md` descriptions match what I recorded in earlier passes.
- **Section A fidelity:** checked on A.1, A.3 and A.7 only, not line by line.

## A.7 Final verdict

**PASS WITH NON-BLOCKING RECOMMENDATIONS.**

- **Critical and Major findings:** none remain unresolved. F1–F6 are resolved at the level this gate requires: binding written principles, named tasks and acceptance gates.
- **Phase 2:** may proceed to T005–T008. It still requires the user’s separate authorization of each task and of any spend, since production approvals remain empty.
- **Why the open items do not block:** none of them changes what Phase 2 must build or record. Each must close before the first task that depends on it.

Non-blocking checklist:

- [ ] F-N1: Haj Ahmed & Bandarkar entry corrected, with a Section B note (with the gate record)
- [ ] F-N5: R3 audit and this re-review recorded; stale status lines fixed (with the gate record)
- [ ] F-N2: H1 magnitude versus discriminant rule clarified; natural contrasts tied to the intervention window (before T013)
- [ ] F-N6: valence–arousal rating source named; Ye et al. entry tightened; H200 attribution cited (before T010)
- [ ] F-N3: replay metric and readout sign convention defined (before T016 and the T017 lock)
- [ ] F-N4: test partition opens only in T020, after the tagged lock and IPR-04 (before T017)

IPR-02 should verify these Phase 2 acceptance gates:

- the native-loader smoke test and manifest verification
- hooked-equals-unhooked equality
- batch-1 reference and equivalence before any batching
- clamp-to-self and replay-to-self identity, with `tokens_per_expert` recomputed
- a measured flip floor
- the engineering positive control detected through both B−C and D−A
- the empirical layer map confirming the layer-19 site and the cross-iteration routers
