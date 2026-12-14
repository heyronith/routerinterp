# Minimal PyTorch runtime specification (T005-P)

**Status:** Research-lead-authorized specification under **T005-P**. Documentation only.  
**Budget:** **$0** (no downloads, remote compute, authorizations, or T006).  
**xLLM source pin:** commit `755c7b3a91081fe0f83500eabd53bd2490b8b745` (inspected locally via shallow fetch).  
**Primary model:** Huginn-500B (`IFM/LoopedLM-P1-moe-huginn-500b`).  
**Discontinued for planned execution:** custom FA3 / xLLM CUDA-extension compilation pipeline (code and T005-B history **preserved** for provenance).

Evidence classes match `docs/MODEL_SPEC.md` (Verified / Provisional / Estimate / Deferred).

---

## 1. Decision summary

| Decision | Status |
| --- | --- |
| Retain Huginn-500B as primary | Finalized |
| Discontinue FA3/xLLM custom compile for planned execution | Finalized |
| Implement a **minimal inference runtime** in standard PyTorch + safetensors + tokenizers | Proposed (implement in a later authorized task) |
| No custom CUDA extensions in the proposed runtime | Finalized principle for this path |
| MoE-Ouro-500B as later replication candidate | Provisional (Phase 5; not automatic) |
| Preserve causal estimands (`docs/CAUSAL_ESTIMAND_SPEC.md`) | Finalized |
| Preserve batch-size-1 reference semantics for `_hashed_normal_state` | Finalized |

---

## 2. Source-to-operation mapping

All paths relative to xLLM commit `755c7b3…` unless noted.

### 2.1 Loader, precision, schedule entry

| Operation | Source | Computational semantics (verified) |
| --- | --- | --- |
| Artifact verify + load | `xllm/paper_part1/artifacts.py` (`load_artifact`) | Manifest SHA-256, closed file layout, BF16 safetensors shards + index + `config.json` + `tokenizer/` |
| Native construction | `xllm/paper_part1/native_inference.py` (`load_native_model`) | `configure_native_runtime()` → `torch.backends.cuda.matmul.allow_tf32 = True`; `init_mode=none`; **`fused_block=False`**, **`fused_output_layer=False`**; construct under default device/dtype **BF16**; `load_state_dict(..., strict=True)`; `eval()` |
| Generation (paper eval) | `generate_native` | Full-prefix recompute; **no KV cache**; greedy or sampling on last-position logits |
| Huginn forward | `xllm/models/looped.py` `Huginn.forward` | Embed → prelude layers → state init → `loop_times` recurrences → coda → output head |

### 2.2 Checkpoint tensor mapping

Verified from Hub `model.safetensors.index.json` for Huginn-500B (metadata only; shards not re-downloaded in T005-P):

| Parameter family | Example keys | Notes |
| --- | --- | --- |
| Token embedding | `embed.weight` | `ParallelEmbedding` / vocab × `model_dim` |
| Per-layer attention | `layers.{i}.attention.{norm,wq,wk,wv,wo}.weight` | GQA projections; pre-attn RMSNorm affine |
| Per-layer MoE | `layers.{i}.moe.{norm,router,experts}.{…}` | All 28 layers MoE when `num_dense_layers` is null/0 |
| Experts (SwiGLU) | `…experts.weight1`, `weight2`, `weight3` | Packed local-expert layout; TP=1 ⇒ all 25 experts local |
| Diagonal injection | `input_injection.{A_log,dt_bias,input_adapter.weight}` | Single module for Huginn path |
| Output | `output.final_norm.weight`, `output.output.weight` | Final RMSNorm + vocab projection |

**Loader rule (proposed runtime):** map safetensors keys 1:1 onto a TP=1, unfused module tree that mirrors these names so `strict=True` load remains valid. Do not invent alternate naming without an explicit remapping table and hash check.

### 2.3 Embeddings and output head

| Step | Source | Semantics |
| --- | --- | --- |
| Embed | `_LoopedModel._begin_forward` → `self.embed(tokens)` then dropout (0.0 at eval) | BF16 embeddings |
| Output | `TransformerOutputLayer.forward` (unfused) | `final_norm(x)` → ColumnParallelLinear → **`.float()` logits** when targets is `None` |

### 2.4 RMSNorm and residual connections

| Step | Source | Semantics |
| --- | --- | --- |
| Group RMSNorm | `xllm/modules/rms_norm.py` | Forward uses `xllm_extension` CUDA ops in stock xLLM. Affine uses **`weight + 1.0`**. `eps = rmsnorm_eps` (1e-6). `num_groups = layernorm_num_groups` (1). |
| Attention residual | `MultiheadAttention.forward` + `residual/base.py` | `out = h + residual` (`residual_func` default **`base`**; Hub config may list `null` → treat as `base`) |
| MoE / FFN residual | `NormalizedMoE` / `NormalizedFeedForwardNetwork` | Same base add residual after dropout |

**Proposed pure-PyTorch RMSNorm (must match):** for each group of features,
`y = (x / sqrt(mean(x²) + eps)) * (1 + γ)` with γ the stored affine weight (zeros init ⇒ scale 1). Validate against a reference implementation / golden vectors before scientific use.

### 2.5 RoPE and grouped-query causal attention

| Step | Source | Semantics |
| --- | --- | --- |
| RoPE table | `rotary_positional_embedding.py` | `freqs[j] = base^(-2j/d)`; complex polar; apply via `view_as_complex` on float32 then cast back |
| GQA | `causal_attention.py` `CausalSoftmaxAttention` | `num_heads=24`, `num_kv_heads=6`, `head_dim=64`, `rope_head_dim=64`, scale `1/sqrt(head_dim)` |
| Backend | config `causal_attn_backend=flash` in recipe/card | Stock path uses FlashAttention when available. **Proposed runtime:** pure PyTorch causal softmax (`backend=None` path already in source: triu −inf mask + FP32 softmax + matmul) or `torch.nn.functional.scaled_dot_product_attention` with explicit causal mask **only after** numerical equivalence to the reference softmax path |
| Native gen | `generate_native` | Forces `cache=None`; Huginn raises if cache provided |

### 2.6 Sigmoid top-2 routing and score normalization

Source: `xllm/modules/moe/router.py` `TopKRouting.forward`.

1. `logits = (x @ Wᵀ)` promoted to **float32**; all-reduce no-op at TP=1.
2. `scores = sigmoid(logits)` (original scores).
3. Optional router bias (Huginn: **false**).
4. `indices = topk(scores, k=2)`.
5. Gather **original** (pre-bias) scores at indices.
6. If `topk > 1`: **renormalize** `scores ← scores / scores.sum(-1, keepdim=True)`.
7. Optional scaling factor (Huginn: none).
8. Cast scores back to activation dtype; `tokens_per_expert = bincount(indices)`.

### 2.7 SwiGLU expert computation and dispatch

Source: `NormalizedMoE.forward` + `Expert.forward`.

1. Pre-MoE RMSNorm on residual stream.
2. Router → scores/indices/`tokens_per_expert`.
3. Flatten tokens; stable argsort of expert indices; permute tokens.
4. Grouped expert MLP: `h1 = silu(x @ W1ᵀ)`, `h3 = x @ W3ᵀ`, `hidden = h1 * h3`, `y = hidden @ W2ᵀ` (stock uses `mgmm`; proposed runtime: sequential per-expert `F.linear` with identical packing).
5. Unpermute with score-weighted combine (`fused_permute_y` / pure index_add equivalent).
6. Shared experts: **0** for Huginn MoE.
7. Dropout (0) + base residual.

### 2.8 Diagonal input injection

Source: `InputInjection` in `looped.py`.

`h ← exp(−dt · a) · h + dt · (W e)` with `dt = softplus(dt_bias)`, `a = exp(A_log)`, `W = input_adapter` (identity-init at construction; trained values from checkpoint). Dtype checks require injection input/state/weight agreement.

Prelude output `e` is re-injected **every** recurrence (`_recur`).

### 2.9 Deterministic recurrent-state initialization

Source: `Huginn.initialize_recurrent_state` / `_hashed_normal_state` when `huginn_state_init == "normal"` and **not training**.

For batch index `b`, position `p`, dim `d` (global):

```
u = fract(43758.5453123 * sin(0.013579*d + 0.021713*p + batch_term + 0.123457))
u ← clamp(u, 1e-6, 1-1e-6)
z = √2 * erfinv(2u − 1) * scale
```

with `scale = sqrt(2 / model_dim)` and **`batch_term = b * 0.037719`**.

**Batch-size-one rule:** reference scientific path uses `B=1`, so `batch_term = 0`. Do **not** silently replace this with a row-independent init. Any future batched init patch must preserve exact `B=1` numerics and be validated separately (see `MODEL_SPEC` instrumentation requirements).

### 2.10 Physical and logical layer schedules

Huginn-500B (`huginn_prelude_layers=8`, `huginn_recurrent_layers=12`, `huginn_coda_layers=8`, `loop_times=8`, hierarchical `none`):

| Phase | Physical layers | Logical executions |
| --- | --- | --- |
| Prelude | 0–7 | Once |
| Per recurrence | inject → 8–19 | ×8 |
| Coda | 20–27 | Once |

`build_loop_execution_schedule` ⇒ `0..7 + (8..19)×8 + 20..27` (**104** physical layer applications). Cross-iteration router feedback can only occur inside layers **8–19**.

### 2.11 Precision and accumulation

| Policy | Verified behavior |
| --- | --- |
| Weights / activations | BF16 |
| Matmul TF32 | Enabled in `configure_native_runtime` |
| Router logits / sigmoid / top-k renormalization | Float32 scores path |
| Attention softmax (eager path) | Softmax in float32, cast back |
| Output logits | `.float()` after projection |
| RoPE | Float32 freqs / complex multiply, cast back |

Proposed runtime must document and freeze the same policy for each experiment condition.

---

## 3. Proposed runtime architecture

```
routerinterp.runtime.minimal_huginn   # proposed package (not implemented in T005-P)
├── load.py          # safetensors + config + HF tokenizer; strict key map
├── norms.py         # pure PyTorch GroupRMSNorm (γ+1)
├── rope.py          # port of RotaryEmbedding / apply_rotary_embeddings
├── attention.py     # GQA causal softmax (eager); optional SDPA after EQ tests
├── moe.py           # sigmoid top-2 router + sequential SwiGLU experts
├── injection.py     # diagonal InputInjection
├── huginn.py        # prelude / init / recur×8 / coda / output
├── hooks.py         # deferred to T007 — sites only specified here
└── reference.py     # optional: thin wrapper calling stock xLLM if available
```

**Dependencies (proposed):** `torch`, `safetensors`, `tokenizers` / `transformers` tokenizer only, `einops` (optional). **Forbidden for this path:** FA3, `xllm_extension`, Triton expert kernels, custom CUDA builds.

**Hardware:** Prefer single GPU with ≥24–40 GiB for BF16 weights (~16.4 GiB) + activations (measure). H100 remains useful for throughput but is **not** required for FA3. CPU-only is for tiny fixtures only.

**Relationship to discontinued pipeline:** retain `modal_jobs/huginn_integration.py`, FA3 compile stages, and `execution_records/t005b/**` as historical provenance. Do not delete. New work must not require those images.

---

## 4. Reference logits / activations / routing traces

### 4.1 From IFM (investigated; not obtained in T005-P)

| Source | Finding |
| --- | --- |
| Hub artifact | Weights + tokenizer + config + manifest; **no** published golden logit dumps located in artifact layout |
| xLLM Part I eval | `eval_native.py` / HellaSwag task reproduce **metrics**, not tensor dumps |
| Paper Appendix C | Describes probe set and frozen-identity intervention **protocol**; does not ship tensor files |

**Action (Deferred):** Contact IFM / open an issue requesting (a) a short fixed-prompt logit dump, (b) one forward’s routing indices/scores for a named prompt hash, under the pinned commit + Hub revision. Until then, treat IFM sources as **inaccessible**.

### 4.2 Source-faithful reference runtime (provisional plan)

1. **Primary reference for numerics:** the proposed pure-PyTorch runtime, locked by unit tests against independently re-derived formulas from §2.
2. **Secondary reference (optional):** stock xLLM `load_native_model` **if** a prebuilt environment becomes available without custom compile in-project — **not** a dependency of the primary path.
3. Self-consistency dump format (to be produced in a later authorized GPU task): for prompt hash P, store BF16/FP32 tensors for selected sites — embed, prelude-out, state-init, end-of-core (layer 19) each iteration, router scores/indices for layers 8–19, final logits — with SHA-256 sidecars.

Published benchmark scores alone are **insufficient** fidelity evidence.

---

## 5. Fidelity-validation specification

### 5.1 Numerical fidelity (required)

| ID | Test | Pass criterion (provisional until measured flip floor) |
| --- | --- | --- |
| F1 | RMSNorm vs closed-form / known vector | max abs err ≤ 1e-5 (fp32) / tight BF16 bound TBD |
| F2 | RoPE vs complex multiply reference | bit-exact on float32 path before cast |
| F3 | Sigmoid top-2 + renormalize vs `TopKRouting` formulas | indices exact; scores ≤ 1e-6 abs (fp32) |
| F4 | SwiGLU expert on synthetic packed groups | match sequential matmul |
| F5 | Diagonal injection closed form | ≤ 1e-5 |
| F6 | `_hashed_normal_state` at B=1 | bit-exact vs formula |
| F7 | Schedule length | exactly 8+12×8+8 layer calls |
| F8 | End-to-end short-prompt logits (self-consistency) | repeated run identity under frozen seeds/backends |
| F9 | Hooked vs unhooked (later T008) | identity within flip floor |

### 5.2 Behavioral validation (required; not sufficient alone)

| ID | Protocol | Source |
| --- | --- | --- |
| B1 | **HellaSwag** val, 0-shot, Part I native scoring (`acc`; protocol in `paper_part1/tasks/hellaswag.py` + `eval_protocol.py`, `max_text_len=256`, N=10 042) | Reproduce published card/paper figure within stated tolerance after runtime lock |
| B2 | **Appendix C frozen-expert intervention** | Iteration 1 natural top-2 **identities**; iterations 2–8 reuse those indices; **recompute and renormalize** scores from current hidden state for fixed identities; compare accuracy vs baseline on the paper’s MC suite (ARC-E/C, BoolQ, COPA, PIQA, MMLU). Probe diagnostics optional (48-input set). |

### 5.3 Explicit non-goals for fidelity

- Matching FA3 vs eager attention without an equivalence study.
- Using a different tokenizer or chat template.
- Silently changing state init for batching.

---

## 6. MoE-Ouro-500B (provisional replication candidate)

| Field | Value (verified metadata 2026-12-14) |
| --- | --- |
| Hub ID | `IFM/LoopedLM-P1-moe-ouro-500b` |
| Hub revision (API `sha`) | `f0e9c8af22c10f34ac716c52495ceb00525f3556` |
| `manifest_sha256` | `f4b8fcb378b7cffcc11810d82dcc10c0884df2ab95a18930d1756ef75ff39172` |
| Architecture | `transformer` with `loop_times=4`, MoE top-2 sigmoid, **no** Huginn prelude/coda sandwich |
| Role | Later Phase 5 comparator (Ouro full-stack loop vs Huginn); **not** primary |

Do not download in T005-P.

---

## 7. Out of scope for T005-P

- Implementing the runtime package.
- Downloading additional checkpoints or producing golden dumps.
- Remote Modal / GPU jobs / authorization consume.
- Starting T006.
- Deleting FA3/xLLM compile code or T005-B evidence.
