# T008-A-R1 — Execution Readiness Corrections

**Baseline:** `75be9eef2678b6bb45f19afb671675455865c9ee`  
**Authorization:** `$0` local preparation. No paid execution.

## Corrections

1. **32-prompt catalog** — eight distinct natural-text prompts per seq bin `{32,64,128,256}`; identities + token hashes archived under `execution_records/t008_a_r1/`.
2. **Pooled disagreement** — executable prompt-clustered pooling, floor comparison, and zero-denominator handling (`t008_pooled.py`). No 2× reinstatement; no 6% floor.
3. **Hooked causal vs original runtime** — compares logits, hidden states (end-of-core + coda), routing identities, and normalized weights.
4. **Exact pins** — production Path-C requires exact `2.6.0+cu124`; verified load metadata (manifest / checkpoint / revision) propagated to every causal condition.
5. **Genuinely detached Modal** — R4 pattern: `app.run(detach=True)` + `spawn` + reconnect/finalize (`launch_detached_t008`).
6. **Stop-on-fail** — mandatory gate failure stops immediately; durable per-prompt checkpoints; complete coverage verification.
7. **Workload recalculation** — forward counts and billable seconds for the actual 32-prompt suite; proposed ceiling **$8**.
8. **Integration tests** — `tests/test_t008_a_r1.py` asserts executable campaign matches preregistration.

## Preserved

- Historical `execution_records/t008_a/` artifacts unchanged.
- Positive control: expert **0**, bias **+5**, id `T008-eng-router-logit-bias-v1`.

## Non-goals

Paid execution; threshold relaxation; scientific dataset access; T009.
