# ITR-01: independent technical review of the Huginn runtime

Dec 14, 2026 · @Ronny

## Verdict

**FAIL — REMEDIATION REQUIRED.**

**Is the current Huginn runtime sufficiently validated to authorize progression to T006?** **No, not yet.** The architecture, schedule, router and frozen-identity logic match xLLM `755c7b3`, and both benchmarks reproduce the paper. Three gaps remain:

- The runtime departs from the stock CUDA computation in one verified place, RMSNorm gain precision (F1).
- It probably departs in a second place, the attention kernel (F3).
- The numerical validation could not have detected either, because it compares the runtime with a reference built from the same formulas (F2).

The remediation is narrow: a one-line fix and one short L40S study, under about $5. T006 can start once the criteria in A.7 are met.

## A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | ITR-01 (Independent Technical Review of Huginn Runtime and Fidelity Validation) |
| Phase | T005 through T005-S2-J; additional gate before T006 (does not replace IPR-02) |
| Reviewer | Claude (Anthropic), model `claude-opus-5-5`; independent of the research team |
| Review date | 2026-12-14 |
| Exact reviewed commit | `f561e4b7d0b764ec767b8b55b11ac627c33390cb` (tip of `origin/main`) |
| Source reference | xLLM-loop `755c7b3a91081fe0f83500eabd53bd2490b8b745` (local clone) |
| Prior review | `reviews/IPR-01-FINAL.md`: PASS WITH NON-BLOCKING RECOMMENDATIONS at `308b13f` |
| Mode | Read-only. No paid compute, downloads, repository changes or new experiments. Local CPU checks were run on a separate clone. |

## A.2 Evidence inspected

**Verified** means I inspected or recomputed it myself. **Reported** means it rests on the team's own execution records. **Inaccessible** means it could not be reached under the review's restrictions.

| Item | Location | Status |
| --- | --- | --- |
| Runtime modules: norms, attention, rope, moe, injection, layers, huginn, load, native\_metadata | `src/routerinterp/runtime/` | verified |
| Independent reference and comparator | `fidelity/independent_forward.py`, `runtime/references.py`, `fidelity/xllm_reference.py` | verified |
| xLLM source for every operator | `rms_norm.py` and `csrc/ops/group_rms_norm_kernel.cu`, `moe/router.py`, `moe/moe.py`, `moe/expert.py`, `mgmm`, `permute_ops.py`, `causal_attention.py`, `fused_ops/attention/flash.py`, `rotary_positional_embedding.py`, `models/looped.py`, `models/transformer.py` | verified |
| Upstream Part 1 evaluation | `paper_part1/evaluator.py`, `eval_protocol.py`, `tasks/hellaswag.py`, `tasks/base.py`, `tasks/task_iterator.py`, `tasks/data.py`, `native_inference.py` | verified |
| Archived Hub config, including non-parameter keys | `tests/fixtures/huginn_500b_metadata/config.json` | verified (archived copy) |
| Parameter and tensor counts | Arithmetic from pinned shapes: 286 tensors, 8,783,251,968 parameters | verified (exact match) |
| S2-G numerical records: 18 comparisons, thresholds, negative tests | `execution_records/t005s2g/` | verified (content); GPU execution reported |
| S2-E cache-boundary bundle | `execution_records/t005s2e/cache_boundary_bundle.json` | verified (content); execution reported |
| S2-J item-level results, hashes, statistics | `execution_records/t005s2j/` | verified: all 14 SHA-256 values and all statistics recomputed independently |
| S2-C, S2-I calibration, ledger, billing, authorization, termination | `execution_records/t005s2c/`, `t005s2i/` | verified (content); platform figures reported |
| Test suite and lint | Local clone at `f561e4b`, CPU torch 2.15 | verified: 420 tests, 409 pass, 6 fail (all network-blocked in my sandbox), 5 skipped; ruff clean |
| Planning docs | `ROADMAP.md`, `docs/MINIMAL_PYTORCH_RUNTIME.md`, `docs/CAUSAL_ESTIMAND_SPEC.md`, `configs/lifetime_budget.toml` | verified |
| Stock xLLM CUDA execution, checkpoint weights, HF datasets, GitHub Actions logs | — | inaccessible (see A.6) |
| Modal pricing | modal.com/pricing | verified (Starter plan: $30 of credits per month) |

## A.3 Executive assessment

**What is solid.**

- **Structure.** The runtime is a faithful structural port of Huginn: tensor mapping, the 8/12×8/8 schedule (112 applications), sigmoid top-2 routing with gathered and renormalized scores, sort-based dispatch, diagonal injection, and the hashed initial state with its batch term. The checkpoint shapes reproduce 286 tensors and 8,783,251,968 parameters exactly.
- **Frozen identities.** The frozen-identity path keeps iteration-1 identities and recomputes and renormalizes the weights, as Appendix C describes.
- **Behavioral numbers.** They reproduce, and I recomputed every statistic from the item files.
- **Execution discipline.** Detached runs, checkpointed resume, verified termination and an honest ledger are good.

**What is not established.** The objective was fidelity to *pretrained Huginn computation*, and that is not shown at the level that routing experiments need.

- **F1.** RMSNorm applies its gain at a different precision than the CUDA kernel. I verified this from source and confirmed it on CPU.
- **F3.** The published evaluation used FlashAttention. The runtime uses eager attention, which rounds attention scores to bf16.
- **F2.** The "independent" reference repeats the runtime's arithmetic operation for operation. All 18 comparisons were bit-exact (error 0.0) on 2–4 random tokens, so they show that the code was refactored consistently, not that it is faithful. F1 passed through undetected.
- **Benchmarks.** The benchmarks are sanity checks. They cannot detect routing-level deviations at the size that matters here.

**Why it matters.** Causal routing effects live at near-tie router decisions. Those are exactly where small, systematic numerical departures change outcomes. Until runtime-versus-source routing agreement is measured against a benign numerical floor, near-tie routing in this runtime cannot be attributed to Huginn. The fix is cheap, so it should come before any T006 data are produced.

## A.4 Findings

Full entries follow, grouped by review area.

| ID | Severity | Finding | Blocks T006? | Owner |
| --- | --- | --- | --- | --- |
| ITR-01-F1 | Major | RMSNorm gain `1+γ` is computed in fp32; xLLM computes it in bf16 before the CUDA kernel | **Yes** | T005 remediation |
| ITR-01-F2 | Major | Numerical validation is common-mode: 2–4 random tokens, bit-exact against a same-formula reference, no source-path comparison | **Yes** | T005 remediation |
| ITR-01-F3 | Major | Eager attention with bf16 scores; the published configuration used `causal_attn_backend = flash` (FA2); the gap is unquantified | **Yes** (backend must be locked) | T005 remediation |
| ITR-01-F4 | Minor | Behavioral protocol and criteria: upstream scores choices as batch rows with distinct initial states; the CI yardstick is wrong for same-item comparison | No | T005 closeout; T008 |
| ITR-01-F5 | Minor | ARC-E raw-versus-normalized ambiguity cannot be resolved from the archive: no per-choice token or character counts | No | T005 closeout (CPU only) |
| ITR-01-F6 | Minor | GPU batch invariance of the batched intervention path is untested | No (before batched data) | T008 |
| ITR-01-F7 | Advisory | Intervention API lacks per-iteration replay and weight clamping | No | T008 |
| ITR-01-F8 | Advisory | Reinjection decay is not yet characterized as a competing pathway | No | T006 |
| ITR-01-F9 | Minor | CI torch (2.5.1 CPU) differs from the run image (2.6.0+cu124); some tests need live network | No | T006 housekeeping |
| ITR-01-F10 | Advisory | HellaSwag `item_id` (`ind`) is not unique: 433 repeated values | No | T005 closeout |
| ITR-01-F11 | Advisory | Budget accounting: Modal credits renew monthly; my Turn-7 cash estimate was too pessimistic | No | Planning |

## Area A — Architecture and source fidelity

**Matches source (verified line by line against `755c7b3`):**

- **Weights and loading.** Tensor names, the `output.*` remap, and expert packing `(n·s, d)` read as `n s d`. `mgmm` with `transpose=True` is the same as `F.linear`. Embeddings are unscaled (`scale_emb=false`) and the head is untied.
- **Attention block.** Pre-norm residuals and GQA with `repeat_kv`. Scale is `1/√64`. RoPE uses a complex float32 table at base 1e6 over all 64 dimensions, then `type_as` back.
- **Router.** Logits are computed in bf16 and then cast to fp32. Sigmoid, then top-2 on the original scores, gather, renormalize, cast to the activation dtype. No bias, no scaling factor, no shared experts.
- **Dispatch.** Stable argsort, `//topk`, a bincount for group sizes, inverse permutation, and a weighted sum. This is identical to the xLLM `torch` permutation backend, which is the config default.
- **Recurrent state and output.** Injection is `exp(−dt·a)·h + dt·(W e)` with the same dtype casts. `_hashed_normal_state` matches operation for operation, including `batch_term = b·0.037719`. The schedule is prelude 0–7, core 8–19 run ×8, coda 20–27. The head applies `final_norm`, then `output`, then `.float()`.
- **Frozen-identity path.** Identities are captured at recurrence iteration 0 and reused at iterations 1–7. Weights are recomputed from the current logits and renormalized. Prelude and coda stay natural.

### ITR-01-F1 — RMSNorm gain precision deviates from the CUDA kernel (Major; blocks T006)

- **Statement.** xLLM evaluates `weight + 1.0` on the bf16 parameter, so the gain is rounded to bf16. Its kernel then computes `x·rstd·float(γ_bf16)`. The runtime and the reference both use `1.0 + weight.float()` in fp32.
- **Evidence.**
  - Source: `xllm/modules/rms_norm.py` (`weight = self.weight + 1.0`), `group_rms_norm_kernel.cu` lines 58–99, and `native_inference.py`, which builds the model under a bf16 default dtype.
  - Runtime: `runtime/norms.py` and `references.py::ref_rmsnorm_affine`.
  - My CPU check (`d=1536`, bf16 parameters, synthetic γ): the gain differs by up to 3.9e-3 relative, and 17–27% of normalized outputs differ from the xLLM formula by at least one bf16 ulp.
  - Runtime and reference were bit-identical to each other in every case.
- **Scientific consequences.**
  - The deviation is systematic per channel and enters all 225 norm applications (112×2 + final), including the input to every router.
  - It is small per element, but it is not noise. It biases exactly the near-tie routing decisions that the interventions act on.
- **Remediation.**
  - Compute the gain as `(weight + 1.0)` in the parameter dtype, then upcast, in the runtime.
  - Re-derive the reference from the kernel, not from the runtime.
  - Add a unit test that encodes the kernel semantics with bf16 parameters.
- **Acceptance.**
  - A CPU test asserts the output is bit-equal to `(x_f·rstd·float(bf16(w+1))).to(bf16)`.
  - The F2 study reports routing agreement between the old and the fixed runtime.

### ITR-01-F3 — Attention kernel differs from the published path (Major; blocks T006 until locked)

- **Statement.** The runtime ports xLLM's `backend=None` path. QKᵀ is rounded to bf16 and multiplied by the scale in bf16 before an fp32 softmax. The archived Hub config sets `causal_attn_backend = flash`, which `load_native_model` does not override, and `flash.py` defaults to FA2. FA2 keeps scores in fp32 accumulators.
- **Evidence.** `fixtures/.../config.json`, `native_inference.py` lines 66–70, `causal_attention.py` lines 106–144, and `runtime/attention.py`. `docs/MINIMAL_PYTORCH_RUNTIME.md` line 81 itself makes the eager path conditional on proven equivalence, and that equivalence was never measured against flash.
- **Scientific consequences.** Rounding scores of magnitude about 10 to bf16 perturbs attention probabilities by roughly 1–2%. This is likely larger than F1. The effect on routing is unknown.
- **Remediation.** Within the F2 study, compare eager attention with PyTorch SDPA on its flash backend, which is FA2-class and needs no build. Then lock one backend for all T006–T010 data.
- **Acceptance.** A backend choice is recorded with its measured routing disagreement against the source-semantics path, under the F2 criteria.

## Area B — Numerical validation

**What S2-G does show (verified from `raw_comparison.json`).**

- It ran 18 comparisons: 3 seeds × lengths 2, 3 and 4 × {natural, frozen}.
- Each comparison covered the embeddings, all 112 post-block activations, router logits, identities and scores, every injection boundary, the final hidden state and the logits.
- Every error was exactly 0.0.
- The negative tests caught an injected expert perturbation (3.5e-3), a block perturbation (1.0) and a perturbation of the reference.
- So the plumbing, hooks, routing-key completeness (112) and frozen wiring are correct.

### ITR-01-F2 — Validation is common-mode, short and uncalibrated (Major; blocks T006)

- **Statement.** The "independent" reference reimplements the runtime's operations in the same order, with the same casts and the same choices. Agreement between two such local paths proves refactoring consistency, not equivalence to the original CUDA runtime.
- **Evidence.**
  - `references.py` is an operation-for-operation twin of `norms.py`, `attention.py`, `rope.py`, `moe.py` and `injection.py`.
  - Bit-exact agreement in bf16 on a GPU is itself the signature of identical arithmetic.
  - `SUMMARY.json` records `claims_pretrained_fidelity: false`. `xllm_reference.py` lists stock xLLM as inaccessible.
  - F1 passed undetected.
- **Further gaps.**
  - Inputs were random tokens at positions 0–3 only. That exercises neither realistic attention patterns nor RoPE beyond four positions, and it covers few dispatch groups.
  - The thresholds (1e-5 for logits and hidden states, 1e-6 for scores) fit self-consistency only. They have no meaning for a cross-implementation bf16 comparison.
  - The "provisional" bf16 bound of 0.02 is unjustified.
  - The perturbation tests show that the comparator detects *divergence between the two paths*. They cannot show detection of errors that both paths share.
- **Scientific consequences.** No measured statement exists of how often this runtime's top-2 routes differ from Huginn's under the published computation. That is the quantity that sets the floor for every routing estimand.
- **Remediation: one L40S study.** Use about 64 natural prompts from HellaSwag and ARC-E, spanning 16–256 tokens. Compare four paths:
  - (a) the current runtime
  - (b) the runtime with the F1 fix
  - (c) (b) with SDPA-flash attention
  - (d) a *source-semantics* path

  For (d), the preferred option is stock xLLM `load_native_model` with `xllm_extension` and FA2 wheels, under a $5 build cap. The project's earlier build failures were all FA3. The minimum fallback is (c) plus kernel-semantics RMSNorm. Also measure a benign floor: the same path at B=1 versus B=2, with identical rows.
- **Report** for every (stage, iteration, layer):
  - top-2 identity disagreement
  - TVD of gate mass
  - router-logit and logit max-abs differences, and KL
  - per-item NLL differences
- **Acceptance (pre-register before running).**
  - Routing-identity disagreement between the locked runtime and the source path is at most 2× the benign floor. A runtime that deviates no more than benign numerical variation adds no artifact of its own.
  - Item-level predictions agree on at least 99% of the subset. Only 2.5% of HellaSwag items have a top-2 NLL margin under 0.5 nats, so noise-level deviations should flip far fewer.
  - A comparison is added at natural lengths up to 256 tokens.
  - If the criteria fail, adopt the source-semantics choices and repeat the study.

## Area C — Behavioral validation (independently recomputed)

All 14 S2-J file hashes match. Coverage is complete and contiguous, every score is finite, and there are no ties. On both sides, `pred` = argmin(NLL) and `acc` = 100·(pred = label) for every item.

| Quantity | Recomputed | Team | Published |
| --- | --- | --- | --- |
| HellaSwag acc (n = 10,042) | 5,582 correct = **55.587%**; Wilson 95% CI 54.61–56.56 | same | 55.10 |
| HellaSwag token-normalized acc | 72.26% | — | — (confirms the paper reports raw acc) |
| ARC-E natural / frozen (n = 2,376) | **81.061% / 71.254%** | same | 80.4 / 70.8 |
| ARC-E paired Δ | **−9.806 pp**; SE 0.779; 95% CI −11.33 to −8.28 | same | −9.6 |
| McNemar (both / natural-only / frozen-only / neither) | 1,627 / 299 / 66 / 384; exact p = 1.54e-36; χ² with continuity correction = 147.46 | same | — |

The HellaSwag label distribution is 2,515 / 2,485 / 2,584 / 2,458. Choice counts in ARC-E: 2,365 items have 4 choices, 7 have 3, and 4 have 5.

**Scoring protocol.**

- Context construction, the BOS rule, whitespace transfer, left truncation to 256 tokens, summed continuation NLL in fp32 and argmin all match upstream `tasks/hellaswag.py` and `evaluator.py`.
- The frozen path keeps identities and recomputes weights, as verified in Area A.

### ITR-01-F4 — The behavioral protocol differs from upstream, and the acceptance yardstick is wrong (Minor; non-blocking)

- **Statement.** Upstream scores all choices of an item as one tensor with `batch_size=1` item and B = n\_choices rows. `_hashed_normal_state` therefore gives choice *k* the batch term *k*·0.037719, so each choice starts from a different initial state. The runtime scores each choice at B = 1, so every choice gets batch term 0. Together with F1 and F3, this makes the comparison with 55.10 and −9.6 protocol-mismatched.
- **Evidence.** `task_iterator.py::tensorize`, `evaluator.py::_choice_result`, `looped.py` lines 488–494, and `fidelity/hellaswag.py` line 265.
- **Wrong yardstick.** Both results come from the *same items*, so the +0.49 pp HellaSwag gap is not sampling error. It is 49 net items, while only 2.5% of items have a top-2 margin under 0.5 nats. The Wilson CI and the ±1.0 / ±1.5 pp tolerances are sanity bounds. They cannot detect routing-level infidelity.
- **Consequences.** The behavioral evidence supports approximate functional equivalence and a correctly wired frozen-identity intervention. It does not support routing fidelity.
- **Remediation.**
  - Relabel B1 and B2 as behavioral sanity checks.
  - In the F2 study, score a subset of about 500 items both upstream-style (B = n\_choices with row terms) and at B = 1. Report the item-level agreement and the NLL shift. This doubles as a first measurement of initial-state sensitivity, which T008 needs.
- **Acceptance.** The report gives the agreement rate and the accuracy difference. After F1 and F3 are fixed, the archived full-benchmark evidence carries over if item-level agreement with the archived predictions is at least 99% on that subset. Otherwise, rerun ARC-E paired (about $3).

### ITR-01-F5 — ARC-E normalization cannot be resolved from the archive (Minor; non-blocking)

- **Statement.** The ARC-E records hold NLLs but no per-choice token or character counts. Upstream's ARC task uses `acc_token`. Appendix C does not say which metric it used.
- **Consequences.** The measured Δ of −9.8 is large and sign-stable, so validity of the frozen-identity mechanism is not in doubt. The absolute 81.06 against 80.4 is ambiguous.
- **Remediation (CPU only).** Tokenize the ARC-E choices with the pinned tokenizer. Compute `acc_token` and `acc_char` from the archived NLLs, for both natural and frozen.
- **Acceptance.** A report gives Δ under all three metrics. The ambiguity is closed if every Δ falls within −9.6 ± 1.5 pp.

## Area D — Scientific suitability

**Sound now.**

- **Cache site.** `PrefixCache` stores the *pre-injection* state after *n* completed recurrences, which is the layer-19 output. End-of-core interventions therefore land before reinjection, as the spec requires.
- **Continuation.** H1 (injection plus layers 8–10) and H2 (the remaining iterations plus coda) both preserve sequence length.
- **Cache equivalence.** At B = 1, both were bit-equal to uncached runs (S2-E; content verified, execution reported).
- **Traces.** Routing keys are never overwritten. Identities, renormalized weights and fp32 logits are stored separately.
- **Batching.** `identical_batch_init` and `replicate_prefix_cache` give every row the B = 1 initial state.

### ITR-01-F6 — GPU batch invariance is untested (Minor; T008, before any batched data)

- **Statement.** Batched rows are tested only against B = 1 on CPU fixtures (`test_t005m_r2/r3`). On GPU, bf16 GEMM kernels can change with batch size, so rows at B > 1 may not bit-match B = 1. That produces router flips that look like intervention effects.
- **Remediation.** Measure the row-level identity disagreement between B = 1 and B ∈ {2, 8, 32} in T008 as part of the flip floor. A start comes free with the F2 benign floor.
- **Acceptance.** Disagreement is reported for each site, and batched runs are used only if it is at or below the locked flip floor.

### ITR-01-F7 — Intervention API gaps (Advisory; T008)

- **Statement.** Identities can be frozen only "from iteration 0 onward", keyed by layer. There is no replay of per-(iteration, layer) identities for condition D, and no weight clamping for condition C if "routes" includes weights.
- **Remediation.** Add both, with hooked = unhooked identity tests.

### ITR-01-F8 — Reinjection as a competing pathway (Advisory; T006)

- **Statement.** Each recurrence adds `dt·W e` and scales the carried state by `exp(−dt·a)`. How much of an end-of-core intervention survives depends on these per-channel factors, which have not yet been read from the checkpoint.
- **Remediation.** In T006, report the distribution of `exp(−dt·a)` and the relative norms of the retained state and the injected update per iteration. The H1 and H2 interpretation should condition on them.

## Area E — Reproducibility and execution integrity

**Sound.**

- **Pins.** The Hub revision, manifest SHA, image ID and dataset SHA-256 are bound into the manifests.
- **Run controls.** Runs use `retries=0`, an explicit maximum runtime and watchdog, and are detached with a disconnect probe. Item-level checkpoints resume by key. Termination is verified (`app.stop`, state STOPPED).
- **Records.** Every historical failure (T005-B R1–R4, S2-B R1/R2, S2-D R1, S2-F R1, S2-H R1) is preserved. Calibration predicted 0.164 s per forward; the realized figures were 0.166 s on ARC-E and 0.195 s on HellaSwag. The 104→112 erratum is fixed, and the ROADMAP correctly holds T006 pending review.

### ITR-01-F9 — CI does not test the production stack (Minor; T006 housekeeping)

- **Statement.** CI installs CPU torch 2.5.1, but the run image pins 2.6.0+cu124. Six tests need live network access to HF and PyTorch. In my sandbox they failed only for that reason: 409 of 420 passed and 5 were skipped. CI logs were inaccessible (403).
- **Remediation.** Pin CI to CPU torch 2.6.0 and mark network tests so they are skipped offline.
- **Acceptance.** CI is green offline, apart from the marked network tests.

### ITR-01-F10 — Non-unique HellaSwag identifiers (Advisory)

- **Statement.** `item_id` repeats for 433 values. Resume uses `index`, so coverage is unaffected.
- **Remediation.** Bind identity to (`index`, `ind`, `source_id`).

## Area F — Compute feasibility

| Measure | Value | Source |
| --- | --- | --- |
| Authorization ledger consumed | $30.10, including $13.05 of T005-B envelopes | `t005s2i/ledger_after.json` |
| Metered this cycle | $28.58 = volumes $19.64 (offset by free storage) + ephemeral compute $8.92 (offset by credits) | `billing_summary_after.txt` |
| S2-I gross compute | $8.62 for about 3.06 L40S-hours | billing before and after S2-I |
| Billed cash this cycle | $0.00 | same |
| Historical platform figure | $5.06 | `configs/lifetime_budget.toml` |

### ITR-01-F11 — Credits renew monthly (Advisory)

- **Statement.** Modal's Starter plan gives $30 of credits per month, and they do not roll over. My Turn-7 planning treated the $30 as one-time, so its cash estimate (about $65) was too pessimistic. The project's choice to count at most $30 of credits toward the $100 lifetime is an accounting rule. It is legitimate, but it is stricter than the platform.
- **Remediation cost.**
  - The F1 fix and the F2/F3/F4 study need about 1,000 forwards at 0.17–0.4 s each, roughly $0.50–$1.50 including startup.
  - The optional stock-xLLM build is capped at $5.
  - An ARC-E rerun, if needed, is about $3.
- **Remaining budget.** On the ledger, $69.90 remains against the $100 target and $24.90 against the $55 conservative target. The remediation fits comfortably, and integrity does not have to be traded for budget.

## A.5 Alternative explanations

- **For "exact agreement across 18 comparisons".** The strongest competing explanation is that both paths execute identical arithmetic. Bit-exactness is what shared code produces, and it is not evidence of fidelity. F1 confirms this.
- **For the behavioral match.** The match is also consistent with a runtime that differs from Huginn in a minority of near-tie routing decisions. HellaSwag accuracy is a coarse, heavily averaged readout. Deviations of the size of F1 and F3 could leave it within ±1 pp while still flipping many routes. The +0.49 pp gap on identical items is unexplained. Plausible causes are F1, F3, and the per-choice batch-row initial state (F4). It is not sampling error.
- **For the −9.8 pp freeze effect.** The intervention is large and its sign is robust, so it is unlikely to be an artifact. Its exact size, however, depends on the unresolved ARC normalization (F5) and on F1 and F3.
- **For future cross-iteration routing effects** (scope check only). Implementation artifacts (F1, F3, F6), initial-state sensitivity (F4) and reinjection dilution (F8) can each mimic or mask representation→routing dependence. That is why the floor and the backend lock must come before T006 data.

## A.6 Unverified or inaccessible evidence

**Reported only.** These depend on the team's records:

- that the GPU jobs ran the committed code in bf16 on an L40S
- the strict load of the real checkpoint (286 tensors; I verified the counts by arithmetic, not on the weights)
- the cache-boundary and S2-G numbers as executed
- dataset SHA-256 values and labels against the HF source
- billing summaries and termination evidence

**Inaccessible.**

- **Stock xLLM CUDA execution.** It needs a GPU and the compiled `xllm_extension`; it is the gold standard the F2 study should approach.
- **Checkpoint weights.** Downloads were prohibited. So the real γ distribution behind F1, and the `A_log` and `dt_bias` values behind F8, are unknown. F1's magnitude was shown with synthetic γ.
- **HF datasets.** My network blocked them.
- **GitHub Actions logs.** API 403.
- **IFM golden tensors.** None are published.

**Not assessed.** The magnitude of F3, which needs a GPU, and anything outside T005.

## A.7 Final verdict

**FAIL — REMEDIATION REQUIRED.**

**T006 authorization: not yet.** The gate clears when all of the following hold:

1. **F1 fixed.** The RMSNorm gain uses bf16 `(weight + 1.0)`, and a kernel-semantics unit test passes.
2. **F2/F3 study executed and archived** under pre-registered criteria:
   - The locked runtime's routing-identity disagreement with the source-semantics path is at most 2× the benign floor.
   - Item-level prediction agreement is at least 99% on the subset.
   - Lengths up to 256 tokens are covered.
3. **Attention backend locked** for all later data, with the measured disagreement recorded.
4. **Archived benchmark evidence carried over.** Either it is shown to carry over to the fixed runtime (at least 99% item agreement), or ARC-E paired is rerun.

Expected cost is under about $5 (about $1.50 without the optional stock-xLLM build). F4–F11 are non-blocking and go to the tasks named in A.4.

**Not required.** I am not asking for a full HellaSwag rerun, more bit-exact self-consistency comparisons, or the IFM golden tensors. None of these would add evidence about fidelity to Huginn.

---

## B. Research-lead disposition (ITR-01-R1)

**Disposition date:** 2026-12-14  
**Baseline for remediation prepare:** `f561e4b7d0b764ec767b8b55b11ac627c33390cb`  
**Authorization:** $0 preparation only (no paid execution in ITR-01-R1)  
**Section A status:** Preserved verbatim above. This section does not rewrite the external report.

### Decision

| Finding | Disposition | Owner |
| --- | --- | --- |
| ITR-01-F1 | **Accepted — remediate now** (RMSNorm param-dtype gain; kernel-derived reference; BF16 fixtures; legacy path retained as path A) | ITR-01-R1 |
| ITR-01-F2 | **Accepted — prepare differential study** (paths A–D; ~64 natural prompts; metrics; pre-registered 2× floor incl. zero-floor rule) | ITR-01-R1 prepare; paid launch separately |
| ITR-01-F3 | **Accepted — backend lock pending study** (eager vs SDPA-flash; FA3 restart forbidden; path C not an independent comparator) | ITR-01-R1 prepare; lock after study |
| ITR-01-F4 | **Accepted — prepare carryover protocol** (≥99% item agreement; B1/B2 historical sanity only; batched vs B=1) | ITR-01-R1 prepare |
| ITR-01-F5 | **Accepted — CPU normalization analysis now** | ITR-01-R1 |
| ITR-01-F6 | Deferred to T008 (deadline registered) | T008 |
| ITR-01-F7 | Deferred to T008 (deadline registered) | T008 |
| ITR-01-F8 | Deferred to T006 (deadline registered) | T006 |
| ITR-01-F9 | Deferred to T006 housekeeping (deadline registered) | T006 |
| ITR-01-F10 | Deferred to T005 closeout / archival hygiene (deadline registered) | T005 closeout |
| ITR-01-F11 | Advisory — planning note only | Planning |

### Gate

**ITR-01 remains FAIL until A.7 criteria are met after the authorized differential study.** ITR-01-R1 is prepare-only: implement F1, archive evidence plans for F2–F5, register F6–F11 deadlines, and stop for research-lead audit. No T006. No automatic retries. No threshold relaxation. Historical T005 evidence preserved.

