# Compute feasibility (IPR-01-R3; amended T005-P-R1)

**Status:** Planning estimates under IPR-01-R3, **amended by T005-P-R1**. **Not expenditure authorization.**  
**Pricing retrieved:** 2026-12-13 from https://modal.com/pricing (re-verified).  
**Authorized spend now:** **$0**.  
**Lifetime envelope (T005-P-R1):** resource **$100** (≤$30 credits); personal max **$70**; conservative cumulative target **$55**. Historical T005-B counts toward these totals via append-only recon.

## 1. Preferred hardware

| Role | Configuration | Status |
| --- | --- | --- |
| Preferred (T005-P) | One GPU ≥~24–40 GiB for BF16 Huginn weights + activations; **H100 80 GB** for throughput | FA3 **not** required for proposed minimal PyTorch runtime |
| Historical stock xLLM | H100/H200 **with FlashAttention 3** | Discontinued for planned execution; provenance only |
| Fallback | **H200** where scientifically or technically necessary | Listed on Modal |
| Alternatives | A100 80 GB / L40S only with cross-backend routing equivalence checks | Provisional |

Keep attention backend and precision policy **fixed** across all conditions of a given experiment. See `docs/MINIMAL_PYTORCH_RUNTIME.md` and `tasks/T005-P.md` §7 for revised bring-up estimates.

## 2. Modal pricing (verified 2026-12-13)

| Resource | USD / sec | ≈ USD / hour |
| --- | ---: | ---: |
| H100 SXM5 | 0.001192 | 4.29 |
| H200 SXM | 0.001386 | 4.99 |
| A100 80 GB | 0.000747 | 2.69 |
| L40S | 0.000553 | 1.99 |
| L4 | 0.000206 | 0.74 |
| CPU | 0.0000131 / core / sec | — |
| Memory | 0.00000222 / GiB / sec | — |
| Volume | 0.09 / GiB / month | — |
| Egress | 0.04 / GiB | — |

Mirrored in `configs/compute.toml`. Existing safeguards, empty production authorizations, and per-run resource approvals are preserved. This document does **not** redesign the budget system.

**Pilot GPU candidate (T005-P-R1):** `L40S` (feasibility + cost). H100 only with written exception. Still requires explicit per-run approval before any spend. Calculator: `routerinterp.models.compute_cost`.

## 3. Memory and storage estimates (Huginn 500B)

| Component | Estimate | Basis / uncertainty |
| --- | --- | --- |
| Model weights (BF16 on disk / resident) | **~16.36 GiB** (17,566,534,280 bytes) | Verified sum of manifest shard sizes |
| Parameters (card) | ~8.78B resident | Card; not re-counted |
| Activation memory | Strongly sequence- and hook-dependent | **Estimate only**; measure in T005/T008 |
| Temporary inference / allocator overhead | Often +20–50% beyond steady weights+activations | Rough rule of thumb; measure |
| Full residual record (design-review scale) | ~88 MB / 256-token forward (**112** logical layer applications × 1536 × bf16) | Reviewer estimate; schedule count verified in `schedule.py` |
| Full router logits | ~1.4 MB / similar forward | Reviewer estimate |
| Output logits (fp32, vocab 250624) | ~1.0 MB / token if fully materialized | ~4×250624 bytes; prefer score only needed positions |
| Artifact policy | Prefer gate-mass summaries, probe projections, window routing; keep **full tensors only for independently selected audit subsets** | Finalized principle |
| CPU / system RAM | Loader + tokenizer + host buffering: plan ≥32–64 GiB host for comfort | Provisional |
| Download volume | ~16.4 GiB weights + tokenizer (~20 MB) + index | Manifest; egress if leaving provider |
| Startup / debugging overhead | Image pull, CUDA init, FA3, failed runs | Add 30–100% contingency on early engineering hours |

**Do not** record every full activation tensor for every intervention.

## 4. Throughput assumptions (transparent; uncertain; T005-M)

Eager PyTorch attention on L40S is expected **slower** than FA3/H100. Until measured, planning uses conservative **0.3–1.0 s** per ~200-token hooked B=1 full forward on L40S (Estimate).

**Batching:** do **not** assume linear speedup in batch size. Use measured or scenario-documented `sec_per_batched_forward` (seconds per forward *call* that covers `batch_size` examples).

**Cached continuations** (after equivalence gate) are kind-specific:

| Kind | Relative cost factor (scenario default) | Notes |
| --- | ---: | --- |
| H1 three-layer measurement window | ≈ 0.12 | Truncated compute; **original sequence length preserved** |
| H2 full-tail | ≈ 0.55 | Remaining loops + coda; **original sequence length preserved** |

| Assumption | Value | Class |
| --- | --- | --- |
| L40S sec / full forward (B=1, ~200 tok) | 0.3–1.0 | Estimate — replace with §3.4 measurements |
| H1 / H2 continuation factors | 0.12 / 0.55 | Scenario defaults until measured |
| Batched call seconds | measured or scenario | **Required** if batch_size > 1 |
| Debug / failed-run multiplier | 1.35 | Planning |

## 5. Stage ceilings under lifetime budget (planning; not authorization)

From `configs/lifetime_budget.toml` (toward **$55** cumulative *target*, reconciled with historical platform billed ≈ **$5.06**; ledger auth ≈ **$13.05** is separate):

| Bucket | Ceiling USD | Notes |
| --- | ---: | --- |
| Historical platform (counted) | **5.06** | R4 workspace billed snapshot |
| Phase 2 instrumentation / fidelity | **15** | L40S smoke, F-suite, staged HellaSwag/Appendix C |
| Phase 3 representations | **7** | Discovery/validation only |
| Phase 4 causal pilot | **14** | H1 then conditional H2; cache/batch only if gated |
| Phase 5 confirmatory | **9** | Sealed test; H3 exploratory |
| Contingency | **4.94** | |
| **Sum** | **55.00** | Planning envelope |
| Currently authorized | **0** | Binding |

**$100** is the **project target**, not automatic abandonment. Crossing it requires **explicit user approval** to continue. Net personal ≥ **$70** stops paid work. Missing/invalid run authorizations remain **fail-closed**. Warn at cumulative planning ≥ **$55**.

**Supersedes** prior open **$250–600** project planning band for go/no-go under T005-P-R1. Older figures remain historical context only.

Use `planning_scenario_table()` in `compute_cost.py` for reproducible scenario math; recalibrate `sec_per_full_forward_b1` / `sec_per_batched_forward` after L40S benchmarks.

## 6. Replication resource notes

**Deferred** (T005-P-R1). MoE-Ouro / 336B / controls remain documented in `MODEL_SPEC` but are not scheduled under the lifetime envelope.

## 7. Deferred measurements (T005 / T008)

- Peak GPU memory by sequence length and hook set (**L40S**).
- Tokens/s and forwards/s for full vs cached continuation (eager attention).
- Routing flip floor under locked precision policy.
- Cost per A–D intervention pack.
- Artifact bytes per run under summary-first logging.
- Prefix-cache and batching equivalence margins.
