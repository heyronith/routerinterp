# IPR-01 remediation design review: routerinterp

Dec 13, 2026 · @Ronny

## Bottom line

With the modifications marked essential below, these amendments would give an adequate foundation for Phase 2. None of the twelve proposals is inadequate. Three are adequate as written and nine need changes.

This is a design opinion on the proposals as written, assessed against repository commit `9395445`. It is not gate clearance. Clearance still needs the committed amendments and an independent check of them.

The five changes that matter most:

1. **F1: magnitude superiority is necessary but not sufficient.** Add random directions shaped like the real activation covariance. Also require that the routing change an intervention causes matches the routing difference seen naturally between affect categories.
2. **F4: H3 needs a sign decomposition.** Split the routing-mediated response into the part that flips with the intervention’s sign and the part that does not. Only the sign-flipping part can show reinforcement or suppression. Test the hypotheses in a fixed order.
3. **F2: intervene at the end of the recurrent block.** That way every router you measure sits on a later iteration. Run the input-ablation diagnostic on the injected term with mean replacement.
4. **F6: integrating Huginn directly is the right call.** Inference never uses the fused blocks (verified in code), so ordinary module hooks are enough. Make the initial recurrent state independent of batch row before batching any conditions.
5. **F12: the positive control is no longer optional.** Without it, a null on H1 or H2 cannot be told apart from a pipeline failure.

## Classification

| Finding | Proposal | Classification | Main reason |
| --- | --- | --- | --- |
| F1 | Routing specificity | Adequate with modifications | Random directions must include covariance-shaped ones; magnitude alone is not specificity |
| F2 | Re-injection and decay | Adequate with modifications | The intervention site must sit at the end of the block; the input ablation should act on the injected term |
| F3 | Causal contrasts | Adequate with modifications | Needs a window-coverage check, defined outcomes, difference-scale inference and a positive control |
| F4 | H3 falsifiability | Adequate with modifications | Needs a sign decomposition, control-relative thresholds and an order for testing |
| F5 | Dataset and constructs | Adequate with modifications | Needs a lexical baseline, a feasibility × pressure design and stylistic controls |
| F6 | Huginn-only model strategy | Adequate with modifications | Pin the manifest and code; patch the batch-row state; hook plain modules |
| F7 | Clustered power | Adequate with modifications | The source caps independent topics at 100 |
| F8 | Human label validation | Adequate with modifications | Set a higher bar for primary categories and a minimum sample |
| F9 | Recurrent-core scope | Adequate with modifications | Add a decodability gate at the intervention site |
| F10 | Governance | Adequate | Also record the roadmap changes that F6 implies |
| F11 | Related-work record | Adequate | — |
| F12 | Advisories | Adequate with modifications | The fused-path check is not needed; the positive control and batch fix become essential |

## F1 · Routing specificity — adequate with modifications

The control set is right in kind. Three gaps remain: what the random null is drawn from, how controls are scaled, and whether magnitude is a sufficient criterion.

**The random null.**

- **Isotropic random directions are too weak a null.** Directions drawn uniformly in 1,536 dimensions fall mostly in subspaces the model rarely uses. An affect direction taken from real activations can beat them only because it lies in a high-variance subspace.
  - *Essential:* draw a second ensemble from the empirical covariance of the state at the intervention site, using discovery data.
- **32 draws are adequate for the paired contrast, not for percentiles.** If inference is “affect effect minus mean random effect, per prompt, tested across topics”, 32 draws estimate that mean to about 0.18 of the random-effect SD.
  - Thirty-two draws cannot support a per-prompt 95th-percentile claim.
  - *Recommended:* use 100 or more draws for the condition-B-only H1 sweep, which is cheap. Keep 32 for the C/D mediation sweeps.

**Scaling the controls.**

- **Norm matching and natural-range scaling conflict.** A random direction scaled to the affect step’s L2 norm may sit many of its own SDs off-distribution.
  - *Essential:* pre-specify one primary scheme and report the other as secondary.
  - Suggested primary: equal L2 norm at the site. Suggested secondary: each concept direction scaled by its own natural SD.
- **Place the natural-range bound on the step, not on each prompt’s result.** Dropping individual prompts that end up out of range removes high-affect prompts from “+” steps only, which biases the sign comparison.
  - *Essential:* tie the bound to the width of the natural 1st–99th percentile range.
  - Drop a strength level entirely if more than a pre-set share of prompts leaves the range.
- **Router-sensitivity-matched controls belong in a secondary analysis.** If the router reads affect more strongly than other directions, that is part of what H1 claims. Matching on router alignment removes it.
  - Use these controls to ask whether effects go beyond the first-order prediction, W·D·δ, where D is the injection’s diagonal decay. That prediction is cheap to compute.

**Magnitude is necessary, not sufficient.** Any fixed direction shifts router logits by a roughly constant W·D·δ. So any direction yields consistent expert-shift patterns across topics, and the cross-topic consistency test also has to be judged against the controls. Specificity needs magnitude plus at least one of the following:

1. **Natural correspondence (essential).** The expert-shift vector the intervention causes resembles the routing difference observed naturally between, for example, desperate narratives and discriminant or neutral narratives on matched topics. It should do so more than each control resembles its own natural contrast. Without this test, the study shows only that some direction moves routers, not that affect does.
2. **Sign antisymmetry and dose–response.** Opposite signs move opposite experts, monotonically across ±0.5, ±1 and ±2 SD.
3. **Discriminant distinctness.** Desperation and frustration produce shift patterns that differ by more than the variation between random draws.

**Also specify:**

- the token positions intervened on (all story tokens as primary; one position as secondary)
- the exact router window
- that the natural SD is measured at the same site and iteration as the intervention
- the flip floor from repeated identical runs, subtracted from flip metrics

## F2 · Input re-injection and decay — adequate with modifications

**The design does separate feedback from input reconstruction.** The prelude output e is identical in conditions B and C, so whatever is rebuilt from e on each iteration cancels in B−C. B−C is therefore the right estimand. The analytic decay and the e-ablation are diagnostics, not tests.

**Fix the site at the end of the recurrent block.**

- The site is the state leaving layer 19, before the next injection, at iteration *t*.
- A site after a middle core layer, such as layer 16, also changes layers 17–19 on the same iteration. That is feedforward, not top-down.
- *Essential:* if a mid-block site is kept, exclude same-iteration routers from the H1 window.
- Choose *t* on validation data. Affect must be decodable at *t*, with at least two iterations left out of 8.

**The analytic decay is exact for the injection step.**

- In xllm-loop, dt = softplus(`dt_bias`) and a = exp(`A_log`), so the per-dimension factor exp(−dt·a) does not depend on the input.
- Report ‖Dδ‖/‖δ‖ for each direction, where D is that diagonal factor.
- Everything after the injection step is nonlinear, so treating the decay as a diagnostic is correct.

**Distribution shift from the e-ablation can be kept acceptable with four changes.**

1. **Ablate the injected term, not e.** Apply the ablation to u = dt·(W·e), which lives in the same space as the state, using the affect direction estimated there. The core sees e only through u, and a direction estimated on the state does not transfer to e’s basis.
2. **Replace the projection with its mean over neutral discovery narratives.** Zeroing it pushes u off-distribution.
3. **Measure the shift.** Compare next-token KL and loss on held-out text against the norm-matched random ablations already proposed. Accept the ablation if it falls within their range.
4. **Check residual decodability.** If affect is still decodable from u after a one-dimensional projection, the ablation is incomplete. Use [LEACE](https://arxiv.org/abs/2306.03819) (closed-form linear concept erasure) instead.

Because the ablation repeats on every iteration, it tests how much the affect readout depends on bottom-up input. It is not a feedback test.

**No-injection comparison (verified).** [moe-middle-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-middle-500b) has no input injection. [moe-middle-input-injection-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-middle-input-injection-500b) has diagonal injection. Otherwise their configs match: Huginn 8/12/8, 25 experts, top-2, state initialised from the input. MoE-Huginn instead starts from a hashed normal state, so compare within this pair, not against the main model. This is an extension for Phase 5, not a requirement.

## F3 · Causal contrasts — adequate with modifications

The contrasts are correct, and calling them controlled contrasts rather than natural mediation is the right framing. They support two claims, each judged against the same contrasts for control directions:

- **Necessity-like (B−C).** Letting routing respond carries part of the intervention’s downstream effect.
- **Sufficiency-like (D−A).** The altered routes alone reproduce part of that effect.

H2 should require both. Neither shows that natural affect drives routing in ordinary use. Only the natural-correspondence test in F1 speaks to that.

**Essential additions:**

1. **Window coverage.** Report the share of B’s total gate-mass change that falls inside the clamp window. If routes outside the window move substantially, C is not “baseline routing”. Pre-set a minimum, such as 80%, or widen the window.
2. **Defined outcomes and measurement points.**
   - For H2: state divergence at the end of the window, plus next-token KL at the coda output.
   - For H3: the affect readout at the end of each later iteration.
   - Fix both before the pilot.
3. **Difference-scale inference.** The mediated share (B−C)/(B−A) is unstable when B−A is small. Make the differences primary. Report the ratio only with bootstrap intervals clustered by topic, and only where B−A clearly exceeds zero.
4. **A clamp that keeps the MoE consistent.** In xllm-loop, `MoE.forward` takes routing scores, expert indices and `tokens_per_expert` from the router, then uses `tokens_per_expert` to size the expert groups. A clamp or replay hook must recompute that count from the clamped indices, or experts receive the wrong tokens.
5. **A positive control for the pipeline (see F12).** Bias router logits toward a fixed expert set, in the style of [Athmaram et al.](https://arxiv.org/abs/2611.22120). Show that D−A and B−C detect it.

The identity checks already proposed are essential and sufficient for C and D.

**Optional:** decompose the direct path (C−A) by freezing attention keys and values to condition A’s. It separates the attention route from the own-position residual route, but H2 does not need it.

## F4 · H3 falsifiability — adequate with modifications

The framework is genuinely falsifiable once equivalence bounds exist, because a negligible routing-mediated change then counts against H3. Keeping suppression and stabilization as outcomes does not weaken that, provided each is defined before the data are seen.

The position on circularity is also sound. Both B and C carry the injected vector, so its direct persistence cancels in B−C. Orthogonal-component readouts can therefore stay supplementary.

**Essential modifications:**

1. **Judge “meaningful” relative to controls.** Random directions also cause routing-mediated changes in the affect readout. H3 support requires the affect intervention’s B−C on its own readout to exceed control directions’ B−C on that same readout.
2. **Split the response by sign.** Compare the B−C response to +k and −k steps:
   - The part that flips with the sign is the odd component. Reinforcement means it has the intervention’s sign; suppression means the opposite sign.
   - The part that does not flip is the even component. It is a generic routing-mediated bias, such as routing that always nudges the readout upward. It must not be classified as reinforcement or suppression.
3. **Test in a fixed order.** First the two-sided test, which acts as the gatekeeper. Only if it passes, the directional classification. Stabilization is a separate secondary hypothesis with its own α, so three outcomes do not inflate false positives.
4. **Define stabilization by dynamics, not by magnitude.** Two options:
   - the ratio of iteration-to-iteration change in the readout across the window, B against C
   - the response to a small second probe perturbation at *t*+*k*, routes free against routes clamped

   Stabilization means lower volatility or a smaller probe response while magnitude is preserved. Suppression means magnitude falls toward baseline. Both must also exceed controls.
5. **Set equivalence bounds from the validation partition** as a fraction of the readout’s natural SD (for example 0.1–0.2 SD), then lock them.

   Call a hypothesis **inconclusive** when its interval spans both the equivalence bound and the minimum meaningful effect.

The independent probe and the functional diagnostics are adequate as proposed. Train the probe on discovery data only, with a method different from the one used to estimate the intervention direction.

## F5 · Dataset and construct validity — adequate with modifications

Adding `relaxed`, using disjoint neutrals, deriving semantic directions from topic contrasts and clustering near-duplicates all fit the gap. The modifications below are needed to separate the constructs from lexical cues, from difficulty and from uncertainty.

Calm and relaxed may not be separable in the model. Pre-state that if they are not, the calmness claim narrows to “low-arousal positive affect”. That is an informative result, not a failure.

**Essential:**

1. **Add a lexical baseline.** The filters catch only explicit emotion words. Implicit cues such as body-language vocabulary remain.
   - Train a bag-of-words classifier on discovery and test it on held-out topics. Compare its accuracy with the probe’s.
   - Regress each direction’s projection on the bag-of-words features and report what is left.
   - If the two match, the representation claim has to be framed as lexically carried affect.
2. **Cross feasibility with pressure in the task controls.** DATASET\_SPEC §5 elicits desperation through infeasibility and pressure, which are the same variables the difficulty controls manipulate.
   - Use a factorial design: feasibility (solvable, infeasible, ambiguous) × stakes or time pressure (low, high).
   - Desperation should respond to pressure when the task is infeasible. A difficulty direction should respond to feasibility whatever the pressure.
   - Without this crossing, the functional validation is confounded by design.
3. **Record the model’s own uncertainty.** Log next-token entropy at the intervention positions and use it as a covariate. Ambiguous tasks manipulate uncertainty about the task, which is not the model’s computational uncertainty.
4. **Integrate `relaxed` fully.**
   - Give it its own leak list (relax, relaxed, relaxing, relaxation).
   - Extend the neutral-validity check to cover it.
   - Recompute the 100-topic intersection for seven categories.
5. **Keep neutrals out of primary contrasts where possible.** Neutral stories were written under a different system prompt. Draw de-noising neutrals from discovery topics only, and prefer affect-versus-affect contrasts when estimating primary directions.

**Recommended, low cost:**

- **Stylistic semantic directions.** First versus third person, and dialogue versus none, vary within the same narratives. They cost no new data.
- **A valence–arousal subspace from a wider emotion sample.** Seven categories cannot fit one. Take 20–30 extra labels from the same source, 1–2 stories per discovery topic. Score them with the [NRC VAD Lexicon v2](https://arxiv.org/abs/2503.23547) (human ratings for over 55,000 English terms), then residualize. This needs forward passes only.

No other external control sources are needed.

## F6 · Model strategy — adequate with modifications

**Integrate Huginn directly.** The engineering lands in the codebase that matters, and go/no-go is decided on the model that will carry the claim.

**The 336b checkpoint (optional).** It is an earlier checkpoint of the same 500b run: same architecture and code, no compute saving. Its value is scientific. It is the only within-architecture replicate available at zero engineering cost, since the model card lists a single training seed. That makes it an optional Phase 5 robustness check, not a pilot.

**Lee et al.: drop it.** Its 408M scale, GPT-2 tokenizer and separate codebase give no transferable engineering and no valid go/no-go. For cheap tests of hooks, clamping and replay, build a tiny random-weight model from the same xllm Huginn class.

That fixture cannot run in today’s CPU-only CI as is. `xllm.modules.fused_ops` imports the flash-attention module unconditionally, and that module loads a CUDA extension. Run the fixture on the GPU, or stub that import in CI.

### Pins (verified 13 Dec 2026)

| Item | Pin |
| --- | --- |
| Checkpoint | [IFM/LoopedLM-P1-moe-huginn-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-huginn-500b), `checkpoint_0119210`, 500,002,979,840 tokens |
| Content hash | `manifest_sha256` `9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421`. It hashes 12 files; the loader rejects any mismatch. The repository already accepts a content hash as an immutable revision. Also record the Hub commit SHA at download |
| Code | [ifm-ai/xllm-loop](https://github.com/ifm-ai/xllm-loop) `755c7b3a91081fe0f83500eabd53bd2490b8b745` (`main` tip at fetch, 18 Oct 2026) |
| Environment | Python 3.12, PyTorch 2.11.0+cu128, FlashAttention 3.0.0 (the xllm-loop release check) |
| Loader | `xllm.paper_part1.native_inference.load_native_model` |

### Instrumentation facts (verified in code)

- **Fused blocks are training-only.** `TransformerBlock.forward` takes the fused path only when `fused_block` is on and the model is training. The native loader also sets `fused_block = False` and `fused_output_layer = False`, then calls `eval()`. Inference therefore runs plain modules, and hooks on each layer’s `moe.router` see every routing decision. No fused-versus-unfused study is needed; replace it with a check that a hooked forward pass equals an unhooked one.
- **Routing is dropless and per token.** No capacity limit was found in `xllm/modules/moe`, so batch composition cannot change which experts a token gets. Numerical batch-invariance still needs checking.
- **The initial recurrent state depends on batch row.** At evaluation the state is a hash of hidden index, position and `0.037719 × row`. Patch the row term to a constant (0, which reproduces batch-size-1 behaviour) before batching conditions. Then batch one prompt under many interventions: equal lengths, no padding.
- **Precision.** Weights load in bf16, and the loader enables TF32 matmuls. Router logits are computed by a linear layer and then cast to fp32. Measure the flip floor under exactly this policy.

### GPUs and attention backends

The xllm `flash` backend uses FlashAttention 2 by default and FlashAttention 3 only when `ENABLE_FLASH_ATTENTION_3=true`. With fused blocks off, plain matmul attention is also allowed. Ampere and Ada GPUs are therefore possible, but they need a cross-backend routing check.

**Recommendation:** one H100 80 GB with FA3. It matches the validated stack and the totals are small. Keep the backend fixed across every condition of an experiment.

| GPU (Modal) | Rate | Fit |
| --- | --- | --- |
| H100 SXM5 80 GB | $0.001192/s (about $4.29/h) | Recommended; FA3 supported |
| H200 SXM | $0.001386/s (about $4.99/h) | The paper’s hardware; use if H100 shows issues |
| A100 80 GB | $0.000747/s (about $2.69/h) | FA2 only; needs a cross-backend check |
| L40S 48 GB | $0.000553/s (about $1.99/h) | FA2 only; needs a cross-backend check |

Rates are Modal’s per-second prices, retrieved 13 Dec 2026. Hourly figures are multiplied out from them.

### Memory

- **Verified:** the weights total 17,566,534,280 bytes (bf16, 4 shards, from the manifest).
- **Estimate:** fp32 logits cost about 1.0 MB per token (250,624 vocabulary entries). 64 rows of 256 tokens would need about 16 GB, so compute logits only at the positions you score.
- **Estimate:** a full residual record is about 88 MB per 256-token forward pass (112 layer applications × 1,536 dims, bf16). Full router logits are about 1.4 MB.
- **Estimate:** a full sweep of around 340,000 forward passes would need hundreds of GB even for router logits alone. Store gate-mass summaries, probe projections and window routing. Keep full tensors only for a random subset.

### Compute budget (estimates, except the rates)

The per-token cost is about 7.3 GFLOP: 112 layer applications × about 28 M active parameters, plus the output head. Assuming 5–15% of H100 peak, that is roughly 0.02–0.06 s per 200-token forward pass with hooks.

| Stage | Work | H100-hours | Cost |
| --- | --- | --- | --- |
| E1 engineering validation | Download, identity checks, flip floor, positive control, throughput | 1–2 | $4–9 |
| S1 scientific pilot | Validation split (240): H1 sweep with full random ensembles; C/D on a subset | 2–5 | $9–21 |
| Confirmatory | Test split (240) plus about 96 AI prompts, about 1,000 forward passes each | 3–9 | $13–39 |
| Generation diagnostics | The native generator recomputes the full prefix for every token (no KV cache) | 2–4 | $9–17 |

E1 plus S1 comes to about $13–30, inside the $40 pilot cap. The full total is roughly $35–85 plus debugging, well inside the $250–600 project estimate. Storage for the weights is about $1.5 a month at the repository’s volume rate.

To cut generation cost, score fixed answer options by log-probability where a diagnostic allows. E1 must measure real throughput and recompute these figures.

### Smallest useful pilot

1. **E1, engineering (one session).** Verify:
   - the manifest
   - quick-start output
   - hooked equals unhooked
   - batched (with the patched state) equals batch size 1
   - clamp-to-self and replay-to-self identity
   - the flip floor across repeat runs and batch compositions
   - that the positive-control routing bias is detected

   Also measure throughput and memory.
2. **S1, scientific pilot (validation split only).**
   - Apply the decodability gate at the end-of-core site (F9).
   - Measure natural SDs and bounds.
   - Run the H1 sweep, and C/D on primaries plus a control subset.
   - Estimate variance components and topic ICC for F7.
   - Lock all settings.
3. **Confirmatory.** Run the test split and AI prompts under the locked settings.

**Roadmap consequence.** This changes T005 (pilot integration), T018 (pilot replication) and T019 (main-model integration). ROADMAP forbids silent re-ordering, so record the remapping as a research-lead amendment (F10).

## F7–F12

**F7 · Statistical power — adequate with modifications.** The plan is correct. Two constraints need writing down:

- **Topics are capped at 100.** The Codrai source has exactly 100 topics, so “more independent topics” cannot come from it. The options are:
  - re-partition before any test access (for example 50/20/30)
  - draw up to 12 stories per cell in the test split
  - add newly generated topics, which brings in a generator confound to document
- **Twenty clusters are few for asymptotic methods.** Use small-sample-corrected cluster-robust intervals or topic-level permutation tests, and treat the AI prompts’ scenario families as their own clusters.

**F8 · Human label validation — adequate with modifications.**

- **Thresholds.** Krippendorff’s conventional bars are α ≥ 0.80 for reliable data and ≥ 0.667 for tentative conclusions. Use ≥ 0.80 for desperation, calmness and relaxed, which carry the claims, and ≥ 0.67 elsewhere.
- **Per-category check.** Also require agreement between raters and source label of at least 80% for each primary category.
- **Task.** Make it forced choice among the seven categories plus “blend/ambiguous”, with raters blind to source labels.
- **Sample.** Use at least 30 items per category across partitions, about 210 in all.
- **Raters.** Use humans as the primary raters. An LLM rater shares the generator’s biases and can only be a supplement.

**F9 · Recurrent-core scope — adequate with modifications.** Add a feasibility gate: affect must be decodable at the end-of-core intervention site on held-out topics. If affect is decodable only in the coda, the top-down claim cannot be tested in this model. That is a valid stop, not a negative result.

**F10 · Governance — adequate.** Also record the roadmap remapping that F6 implies (T005, T018, T019) as a research-lead amendment.

**F11 · Related work — adequate.** Include:

- the IFM Part I paper as the model source
- [Marbut & Wheeler](https://arxiv.org/html/2606.04160) on steering that bypasses routing
- [Sun et al.](https://arxiv.org/abs/2604.03147) on the valence–arousal subspace

**F12 · Advisories — adequate with modifications.**

- **Fused versus unfused equivalence:** drop it, since inference never uses fused blocks. Replace it with hooked-versus-unhooked identity and a fixed attention backend.
- **Positive controls:** promote from advisory to essential, and complete them before any H1 or H2 result is interpreted (see F3).
- **Fixed batch layout:** essential in Phase 2, through the state patch described in F6.
- **Comparison checkpoints, verified:**
  - no injection: moe-middle-500b against moe-middle-input-injection-500b
  - non-recurrent and depth-matched: [moe-ff112-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-ff112-500b) (112 plain layers, no loop, the same depth as Huginn’s 8 + 12×8 + 8 unrolled)
  - dense recurrent: dense-huginn-500b, not re-checked in this pass
  - these are Phase 5 extensions
- **Preregistration tag and project naming:** adequate.

## Essential requirements versus optional extensions

Write every essential item into the protocol, spec or roadmap before Phase 2 starts, even where it is implemented later. None of them adds material compute.

| Item | Finding | Class | Implemented in | Cost |
| --- | --- | --- | --- | --- |
| Covariance-shaped random ensemble; one primary scaling scheme; bound applied to the step | F1 | Essential | T013 | Negligible |
| Natural-correspondence criterion alongside magnitude | F1 | Essential | T013, T017 | Low |
| End-of-block intervention site (or same-iteration routers excluded) | F2 | Essential | Protocol now | None |
| Mean-replacement ablation on the injected term, with a shift check | F2 | Essential (diagnostic) | T015–T016 | Low |
| Window coverage, defined outcomes, difference-scale inference | F3 | Essential | Protocol now | None |
| Clamp hook that recomputes `tokens_per_expert` | F3, F6 | Essential | T007 | Low engineering |
| Control-relative H3, sign decomposition, test order, stabilization metric, bounds | F4 | Essential | Protocol now | None |
| Lexical baseline; entropy covariate; full `relaxed` integration | F5 | Essential | T007, T009, T011 | Low |
| Feasibility × pressure design for the AI prompts | F5 | Essential | T009 spec | Prompt-writing time |
| Checkpoint and code pins; batch-row state patch; hooked-equals-unhooked check | F6 | Essential | T005–T008 | Low |
| Plan for the 100-topic cap | F7 | Essential | Before the confirmatory lock | None |
| Label thresholds and sample | F8 | Essential | T009 | Rater time |
| Decodability gate at the end-of-core site | F9 | Essential | T011–T012 | Negligible |
| Routing positive control | F12 | Essential | T008 | Low |
| Roadmap remap recorded | F10 | Essential | Now | None |
| 100+ random draws for the condition-B sweep | F1 | Recommended | T013 | Low |
| Stylistic semantic directions | F5 | Recommended | T010 | None |
| Router-sensitivity-matched controls | F1 | Optional (secondary) | T013 | Low |
| LEACE erasure if a one-dimensional ablation is incomplete | F2 | Optional | T015 | Low |
| Attention key/value freeze to split the direct path | F3 | Optional | T015 | Low |
| Valence–arousal subspace from 20–30 extra emotions plus NRC VAD | F5 | Optional | T010–T011 | Low |
| 336b replicate; moe-middle pair; moe-ff112; dense-huginn | F6, F12 | Optional (Phase 5) | T021 | Low to moderate engineering |
| Held-out set from another text generator | F5 | Optional | T011 | Moderate |

## Sources

Repository and code inspected directly:

- [heyronith/routerinterp](https://github.com/heyronith/routerinterp) at `9395445`
- [ifm-ai/xllm-loop](https://github.com/ifm-ai/xllm-loop) at `755c7b3`: `xllm/models/looped.py`, `xllm/models/transformer.py`, `xllm/modules/moe/moe.py`, `xllm/models/fused_blocks/moe.py`, `xllm/modules/fused_ops/attention/flash.py`, `xllm/paper_part1/native_inference.py`, README

Model cards, configs and manifests:

- [IFM/LoopedLM-P1-moe-huginn-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-huginn-500b) (card and `artifact_manifest.json`)
- [moe-middle-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-middle-500b), [moe-middle-input-injection-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-middle-input-injection-500b) and [moe-ff112-500b](https://huggingface.co/IFM/LoopedLM-P1-moe-ff112-500b) (`config.json`)

Prices: [Modal pricing](https://modal.com/pricing).

Literature:

- [Haj Ahmed & Bandarkar 2026](https://arxiv.org/abs/2612.12529)
- [Athmaram et al. 2026](https://arxiv.org/abs/2611.22120)
- [Marbut & Wheeler 2026](https://arxiv.org/html/2606.04160)
- [Sun et al. 2026](https://arxiv.org/abs/2604.03147)
- [Belrose et al. 2023, LEACE](https://arxiv.org/abs/2306.03819)
- [Mohammad 2025, NRC VAD Lexicon v2](https://arxiv.org/abs/2503.23547)
