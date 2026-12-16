# T008-A — Instrumentation Validation Preparation

**Baseline:** `68cf08d84254b62ddd5aa5f9068c4606aab36eb0`  
**Authorization:** `$0` preparation only. No paid launch.

## Production preflight

- Exact pinned checkpoint: Hub revision `f1321d5272a11348d5093ad7ab1d310eb9de2e11`, checkpoint `checkpoint_0119210`, manifest `9737e916…`.
- Exact torch `2.6.0+cu124`, L40S, BF16 parameters, live exclusive FlashAttention (`SDPBackend.FLASH_ATTENTION` fail-closed).
- In-place Path-C switching refreshes frozen `model.cfg` metadata to match live modules.
- Pretrained execution disables CPU-fixture allowances (`allow_cpu_fixture=False`).
- Measurement records must be complete and finite (`assert_complete_measurement_records`).
- Zero-bias negative control is mandatory; `run_zero_bias_control=False` raises.

## Validation campaign (executable; GPU not launched)

1. Hooked vs unhooked numerical equality  
2. Repeated B=1 routing stability  
3. Clamp-to-self and replay-to-self identity  
4. Complete A–D causal execution with finite records  
5. Captured reinjection equation verification  
6. Predetermined router-logit positive control (`T008-eng-router-logit-bias-v1`, expert **0**, bias **+5**), including downstream hidden-state effects and zero-bias / random negatives  
7. Prefix-cache equivalence across diverse natural-text inputs and multiple recurrence boundaries  
8. Hooked and unhooked throughput and peak GPU memory  

Intervention batching remains disabled.

## Engineering intervention window

Documented in `execution_records/t008_a/engineering_intervention_window.json`:

- End-of-core physical layer **19**
- Primary measurement layers **8–10** on iterations after the intervention boundary
- Frozen expert ID **0** and logit bias **+5**
- Independent of the sealed scientific dataset

## Statistical preregistration

Locked before GPU (`prereg_id`: `T008-instrumentation-validation-prereg-v1`):

- Prompt selection / sample sizes (N=32 natural-text; seq bins 32/64/128/256)
- Primary measurement metrics and exact identity requirements
- Prompt-clustered pooled routing-disagreement analysis (replaces retired per-site 2×)
- Zero-denominator handling: floor rate 0 ⇒ observed disagreement must be exactly 0
- Positive-control acceptance criteria
- Failure and stopping rules

Does **not** reinstate the retired per-site 2× criterion or impose a universal 6% detection floor.

## Budget and execution readiness

Proposed campaign ceiling **$5** (CPU preflight ≤$0.15 + L40S ≤$4.50). Requires research-lead expenditure approval before launch.

Procedure: CPU remote preflight → host checkpoint assert → detached Modal L40S with durable volume checkpoints → verified termination. Wired in `modal_jobs/t008_runtime.py`.

## Explicit non-goals (T008-A)

Paid launch; scientific (sealed) dataset access; affect-direction estimation; H1–H3 testing; T009.

## Artifacts

`execution_records/t008_a/` — execution plan, cost plan, preregistration, campaign suite, intervention window, Modal prepare report.
