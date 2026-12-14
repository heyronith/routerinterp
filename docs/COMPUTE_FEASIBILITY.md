# Compute feasibility (IPR-01-R3)

**Status:** Planning estimates under IPR-01-R3. **Not expenditure authorization.**  
**Pricing retrieved:** 2026-12-13 from https://modal.com/pricing (re-verified in this task).  
**Budget:** current authorized spend remains **$0**.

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

**Pilot GPU candidate (planning):** `H100` (was L4). Still requires explicit per-run approval before any spend.

## 3. Memory and storage estimates (Huginn 500B)

| Component | Estimate | Basis / uncertainty |
| --- | --- | --- |
| Model weights (BF16 on disk / resident) | **~16.36 GiB** (17,566,534,280 bytes) | Verified sum of manifest shard sizes |
| Parameters (card) | ~8.78B resident | Card; not re-counted |
| Activation memory | Strongly sequence- and hook-dependent | **Estimate only**; measure in T005/T008 |
| Temporary inference / allocator overhead | Often +20–50% beyond steady weights+activations | Rough rule of thumb; measure |
| Full residual record (design-review scale) | ~88 MB / 256-token forward (112 layer applications × 1536 × bf16) | Reviewer estimate; treat as order-of-magnitude |
| Full router logits | ~1.4 MB / similar forward | Reviewer estimate |
| Output logits (fp32, vocab 250624) | ~1.0 MB / token if fully materialized | ~4×250624 bytes; prefer score only needed positions |
| Artifact policy | Prefer gate-mass summaries, probe projections, window routing; keep **full tensors only for independently selected audit subsets** | Finalized principle |
| CPU / system RAM | Loader + tokenizer + host buffering: plan ≥32–64 GiB host for comfort | Provisional |
| Download volume | ~16.4 GiB weights + tokenizer (~20 MB) + index | Manifest; egress if leaving provider |
| Startup / debugging overhead | Image pull, CUDA init, FA3, failed runs | Add 30–100% contingency on early engineering hours |

**Do not** record every full activation tensor for every intervention.

## 4. Throughput assumptions (transparent; uncertain)

Design-review order-of-magnitude (not measured here): ~7.3 GFLOP/token active path; at 5–15% of H100 peak → roughly **0.02–0.06 s** per ~200-token hooked forward.

| Assumption | Value | Class |
| --- | --- | --- |
| Forward time / 200-token hooked pass | 0.02–0.06 s | Estimate |
| Useful utilization after overhead | 0.5–0.8 of raw forward time in early engineering | Estimate |
| Scientific pilot forward count | Highly design-dependent (conditions × strengths × ensembles × prompts) | Deferred to T017 planning |

## 5. Stage cost estimates (H100; GPU-seconds only, ± wide uncertainty)

| Stage | Work (planning) | H100-hours | GPU $ (approx.) | Notes |
| --- | --- | ---: | ---: | --- |
| E1 Engineering validation | Download verify, smoke, identity, flip floor, positive control, throughput | 1–3 | **$4–13** | Plus download/debug overhead |
| S1 Scientific pilot | Validation-oriented H1/C/D sweeps with ensembles | 2–8 | **$9–34** | Dominated by ensemble size and window logging |
| Confirmatory (later) | Sealed test + ~96 AI prompts | 3–12 | **$13–52** | Only after locks; not authorized now |

**CPU/memory/volume/egress** add smaller but non-zero amounts; include in per-run envelopes when authorized.

### Caps (unchanged planning figures; not authorization)

| Cap | USD | Status |
| --- | ---: | --- |
| Proposed pilot cap | **40** | Retained until measured throughput justifies revision |
| Full project planning estimate | **250–600** | Retained |
| Currently authorized | **0** | Binding |

If measured T005/T008 throughput is slower than assumed, **revise estimates upward** before requesting spend; do not silently burn the pilot cap.

## 6. Replication resource notes (optional Phase 5)

| Checkpoint | Weight scale (planning) | Notes |
| --- | --- | --- |
| Huginn 336B | Similar architecture; expect same order ~16 GiB class unless card differs | Verify manifest at adoption |
| MoE-middle pair | Same dim/experts as Huginn sandwich | Injection comparison |
| Dense Huginn | Same sandwich; no experts | May change activation patterns |
| MoE-FF112 | 112-layer feedforward MoE | Likely higher activation cost per forward |

Do not automatically authorize every comparison.

## 7. Deferred measurements (T005 / T008)

- Peak GPU memory by sequence length and hook set.
- Tokens/s and forwards/s under FA3 on H100 (and H200 if used).
- Flip floor under locked precision policy.
- Artifact bytes per run under summary-first logging.
- Cross-backend equivalence if a non-FA3 path is ever used.
