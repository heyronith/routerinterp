# Model specification (IPR-01-R3; amended T005-P)

**Status:** Research-lead-authorized model-strategy under IPR-01-R3, **amended by T005-P** (minimal PyTorch runtime transition). Documentation only for T005-P.  
**Prerequisite:** IPR-01-R2 approved at `09104ba71628929a172ef29cd52d6ecb5dfb82b9`.  
**T005-P / T005-P-R1 do not** download weights, run GPU jobs, consume authorizations, or start T006.  
**T005-P-R1:** lifetime budget $100 / personal $70 / target $55; Huginn-500B only; replication deferred; L40S feasibility path; logical schedule **112**.

## Evidence classes

| Label | Meaning |
| --- | --- |
| **Verified** | Inspected directly from public metadata or source in this task (no weight download). |
| **Provisional** | Planning setting subject to later lock / empirical check. |
| **Estimate** | Derived figure; not measured on this project’s hardware. |
| **Deferred** | Binding requirement for a later authorized task (e.g. T005–T008). |
| **Inaccessible / not re-verified** | Reported elsewhere; not independently confirmed here. |

---

## 1. Final model strategy (F6) — finalized principles

1. **Remove Lee et al. Looped MoE from planned execution.** Do not integrate another pretrained pilot model.
2. Use **`IFM/LoopedLM-P1-moe-huginn-500b`** for:
   - Engineering validation.
   - Exploratory scientific pilot.
   - Confirmatory experiments.
3. Distinguish these stages by **experimental purpose, data partitions, and methodological locks**, not by model identity.
4. Retain the **336B-token** Huginn checkpoint only as an **optional within-architecture robustness** comparison (Phase 5; not automatic).
5. For inexpensive engineering tests, consider a **tiny randomly initialized fixture** from the same Huginn architecture class. Do not integrate another pretrained model for tooling.

Configuration mirror: `configs/model.toml`.

---

## 2. Primary model provenance

### 2.1 Verified pins (2026-12-13)

| Field | Value | Status |
| --- | --- | --- |
| Hub ID | `IFM/LoopedLM-P1-moe-huginn-500b` | Verified (HF API) |
| Hub revision (immutable commit) | `f1321d5272a11348d5093ad7ab1d310eb9de2e11` | Verified (HF API `sha`; single commit “Initial release” 2026-10-02) |
| Checkpoint ID (training) | `checkpoint_0119210` | Verified (`artifact_manifest.json` → `source.checkpoint_id`) |
| Training tokens (card) | 500,002,979,840 | Verified (model card) |
| `manifest_sha256` | `9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421` | Verified (matches external review; field in `artifact_manifest.json`) |
| Format | `xllm-native-bf16-safetensors`, 4 shards | Verified |
| Weight bytes (sum of shard `size_bytes`) | 17,566,534,280 (~16.36 GiB) | Verified from manifest sizes (hashes not re-downloaded) |
| License | Apache-2.0 (`license: apache-2.0` on card; `LICENSE` file listed in manifest) | Verified metadata |
| Gated / private | false / false | Verified |
| Architecture | `huginn` | Verified (`config.json`) |
| Resident parameters (card) | 8,783,251,968 | Verified (card; not re-counted from tensors) |
| Activated parameters / token (card) | 1,566,165,504 | Verified (card) |
| `model_dim` | 1536 | Verified |
| `vocab_size` | 250624 | Verified |
| Tokenizer | Hugging Face tokenizer under `tokenizer/` (card: derived from IFM/K2-Horizon-3.7B; see `NOTICE`) | Verified path/type; NOTICE content not fully audited here |
| Loader | `xllm.paper_part1.native_inference.load_native_model` | Verified (card + source at pinned commit) |
| Code repository | https://github.com/ifm-ai/xllm-loop | Verified |
| Code commit | `755c7b3a91081fe0f83500eabd53bd2490b8b745` | Verified (GitHub API; message “Update links to Part I paper in README”; 2026-10-19) |

**Agreement with external design review:** checkpoint ID, `manifest_sha256`, loader path, and code commit SHA match the reviewer-reported pins. No silent acceptance of unverified values.

### 2.2 Discrepancies / notes

| Item | Note |
| --- | --- |
| Paper title wording | Card: “…Recurrent-State **Organization**”. arXiv Part I (`2610.23036`): “…Recurrent-State **Design**”. Same project; cite arXiv ID when claiming the paper. |
| Hub tip vs manifest | Hub `sha` `f1321d5…` is the immutable revision to record at download. Manifest integrity is enforced by `manifest_sha256` over listed files. |
| Shard content hashes | Listed in manifest; **not re-hashed locally** (no weight download). Integrity check deferred to T005 download+verify. |
| Trained `A_log` / `dt_bias` values | Not read (would require weight load). Per-dimension decay rates deferred to instrumentation. |
| FA3 / GPU claim (historical) | Card requires CUDA + FlashAttention 3 for the **stock xLLM** path. Part I paper runs attributed to H200 + FA3 in upstream docs (IPR-01-F-N6). |
| Runtime transition (T005-P) | **Custom FA3/xLLM compilation discontinued** for planned project execution after T005-B image-build failures. Proposed path: **minimal PyTorch runtime** without custom CUDA extensions (`docs/MINIMAL_PYTORCH_RUNTIME.md`). Stock xLLM+FA3 code and T005-B evidence remain for provenance only. |

### 2.3 Dependencies

| Dependency | Requirement | Status |
| --- | --- | --- |
| xllm-loop (semantics pin) | Commit `755c7b3…` — **source of truth for computational semantics** | Verified pin |
| Proposed runtime | Standard **PyTorch + safetensors + tokenizers**; no FA3 / `xllm_extension` / custom CUDA | T005-P specification |
| Historical stock path | Python 3.12, PyTorch 2.11+cu128, FlashAttention 3 (card) | Preserved; not required for proposed path |
| Attention backend | Keep backend **fixed** within each experiment; proposed default = pure causal softmax (or SDPA only after equivalence) | Finalized principle |
| Precision | BF16 weights; TF32 matmul policy as in `native_inference.configure_native_runtime` | Verified in source |
| Not a `transformers` AutoModel checkpoint | Native key layout / loader semantics required | Verified (card) |

---

## 3. Anticipated architecture (verified from config + source; empirical map deferred to T006)

### 3.1 Layer sandwich (zero-based)

| Block | Config fields | Layer index range | Runs |
| --- | --- | --- | --- |
| Prelude | `huginn_prelude_layers = 8` | 0–7 | Once |
| Recurrent core | `huginn_recurrent_layers = 12` | 8–19 | `loop_times = 8` iterations |
| Coda | `huginn_coda_layers = 8` | 20–27 | Once |
| Total physical layers | `num_layers = 28` | 0–27 | — |

**Verified in `Huginn.forward` (commit `755c7b3`):** prelude `range(loop_start_layer)` → initialize state from prelude output → `_run_recurrences` → coda `range(loop_end_layers, num_layers)`.

**Cross-iteration feedback locus (F9 architecture portion):** only routers inside layers **8–19** can receive state shaped by a prior iteration. An affect signal formed only in the coda (20–27) **cannot** feed back into earlier-layer routing on a later iteration. T006 must list routers that can receive cross-iteration input and restate the research-question locus for this architecture.

### 3.2 MoE routing

| Field | Value | Status |
| --- | --- | --- |
| Experts | 25 | Verified |
| Activated | top-2 (`num_activated_experts = 2`) | Verified |
| Score function | sigmoid (`moe_router_score_func`) | Verified |
| Renormalization | Top-k scores renormalized when `topk > 1` | Verified (`TopKRouting`) |
| `tokens_per_expert` | `bincount` of selected indices; used to size expert groups | Verified (`router.py` / `moe.py`) |
| Shared experts | 0 | Verified |

### 3.3 Input injection and state init

| Mechanism | Behavior | Status |
| --- | --- | --- |
| Injection | Diagonal: `h ← exp(−dt·a)·h + dt·(W·e)` with `dt=softplus(dt_bias)`, `a=exp(A_log)` | Verified (`InputInjection`) |
| Prelude output `e` | Re-injected every recurrence (`_recur` calls injection then layers 8–19) | Verified |
| State init | `huginn_state_init = "normal"`; at eval, `_hashed_normal_state` with **batch-row term** `batch * 0.037719` | Verified |

### 3.4 Native inference path (fused blocks)

**Verified:** `load_native_model` sets `model_config.fused_block = False` (and related fused flags), constructs in BF16, `model.eval()`.

**Verified:** `TransformerBlock.forward` takes the fused path only when `fused_block` is on **and** `self.training`.

**Finalized instrumentation principle:** replace unnecessary fused-versus-unfused studies with **hooked-versus-unhooked** equivalence under the native inference path. Deferred implementation: T007–T008.

---

## 4. Instrumentation and numerical requirements (deferred implementation)

Do **not** implement hooks or initialization patches in IPR-01-R3.

| Requirement | Principle | Task |
| --- | --- | --- |
| Batch size | Initially use **batch size 1** as the reference implementation | T005–T008 |
| Batching interventions | Before batching, demonstrate numerical equivalence to batch-1 | T008 |
| Row-independent state init | If a patch is necessary, preserve batch-1 behaviour and independently validate the patch | T005/T008 |
| Clamp-to-self / replay-to-self | Identity within stated tolerance | T007–T008 |
| `tokens_per_expert` | Recompute after clamp/replay | T007 |
| Flip floor | Measure under intended BF16/TF32/FA3 policy via repeated identical runs | T008 |
| Positive control | Predetermined engineering router-logit intervention (independent of scientific dataset) | T008 |
| Intervention site | End of recurrent core (reported layer 19 output) before next injection; verify in T006 | T006–T013 |
| Readout / routing window | Per `docs/CAUSAL_ESTIMAND_SPEC.md` | T006+ |
| Attention backend / precision | Fixed across conditions of each experiment | T005+ |

---

## 5. Engineering validation sequence (minimum; T005/T008)

1. Checkpoint integrity verification against `artifact_manifest.json` / `manifest_sha256`.
2. **Minimal-runtime** smoke + numerical fidelity suite (see `docs/MINIMAL_PYTORCH_RUNTIME.md` §5); published benchmarks alone are insufficient.
3. Behavioral gates: Part I **HellaSwag** protocol and **Appendix C** frozen-identity expert intervention.
4. Hooked-versus-unhooked equivalence.
5. Repeated-run numerical checks (flip floor).
6. Route freezing / replay identity (clamp-to-self, replay-to-self).
7. Positive-control detection through B−C and D−A.
8. Throughput and memory benchmarking.

Tiny random-weight Huginn fixture may support early hook/clamp tests; it does not replace checkpoint validation.

**Batch-size-one:** reference path uses `B=1` so `_hashed_normal_state` batch term is 0. Do not silently introduce row-independent initialization.

---

## 6. Scientific pilot and confirmatory stages (same model)

| Stage | Model | Data | Purpose |
| --- | --- | --- | --- |
| Engineering validation | Huginn 500B (+ optional tiny fixture) | Synthetic / smoke prompts | Pipeline correctness |
| Exploratory scientific pilot | Huginn 500B | Discovery extraction; **validation** calibration | Representation validity at end-of-core site; natural ranges; routing specificity; A–D feasibility; variance / topic dependence; sample-size planning |
| Confirmatory | Huginn 500B | **Sealed test** (+ locked settings) | Pre-registered endpoints only |

Representation-validation failure is a **feasibility limitation**, not falsification of the feedback mechanism.

---

## 7. Replication candidates (Phase 5; not automatically authorized)

Verified public Hub presence and config fields (2026-12-13 / T005-P 2026-12-14); licensing Apache-2.0 on cards inspected:

| Candidate | Hub ID | Scientific role | Config notes (verified) |
| --- | --- | --- | --- |
| **MoE-Ouro-500B (deferred; was provisional)** | `IFM/LoopedLM-P1-moe-ouro-500b` | Full-stack loop MoE comparator — **deferred under T005-P-R1 lifetime budget** | Metadata retained; not scheduled |
| Huginn 336B | `IFM/LoopedLM-P1-moe-huginn-336b` | Within-architecture training-stage robustness | Same 8/12/8 Huginn; diagonal injection; normal state init |
| MoE-middle (no injection) | `IFM/LoopedLM-P1-moe-middle-500b` | Input-injection comparison (pair) | `huginn_input_injection=none`; `state_init=input` |
| MoE-middle + injection | `IFM/LoopedLM-P1-moe-middle-input-injection-500b` | Input-injection comparison (pair) | `diagonal` injection; `state_init=input` |
| Dense Huginn | `IFM/LoopedLM-P1-dense-huginn-500b` | Recurrence without expert routing | `num_experts=0` |
| MoE-FF112 | `IFM/LoopedLM-P1-moe-ff112-500b` | Depth-matched non-recurrent MoE | `arch=transformer`, 112 layers, `loop_times=1` |

Prioritize after the primary pilot by scientific contribution. Resource estimates: see `docs/COMPUTE_FEASIBILITY.md`. Full integration deferred to T021 (and related Phase 5 tasks). MoE-Ouro is **not** a substitute for Huginn-500B as primary.

---

## 8. Project naming (F12 advisory)

Package and repository name `routerinterp` collides with the RouterInterp paper codebase (Lasy et al.). Record as a **pre-publication renaming requirement**. No rename in IPR-01-R3.

---

## 9. Explicitly out of scope for this document

- Weight download or hash re-computation of shards.
- Hook / init-patch implementation.
- Modal execution or GPU jobs.
- Clearing IPR-01 (requires independent re-review after remediations).
