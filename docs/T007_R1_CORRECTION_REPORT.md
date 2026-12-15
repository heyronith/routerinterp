# T007-R1 — Causal Instrumentation Corrections

**Baseline:** `6aadcf44eea072ce05affdfe26e304a9de19e333`  
**Authorization:** `$0` local only.

## Corrections

1. **Fail-closed routing overrides** — Explicit iteration/layer keys, complete source coverage, unique integer expert identities, finite nonnegative BF16-compatible normalized weights (`routing_override.py`, `moe.py`).
2. **Route reproduction** — Causal packs verify C reproduces A and D reproduces B at every targeted site; untargeted `(iteration, layer)` sites remain free.
3. **Path-C vs fixtures** — Pretrained causal executions require locked Path-C; CPU fixtures are an explicit separate runtime mode (`geometry.assert_causal_runtime_policy`).
4. **Matched A–D encoding** — Enforce B=1 / row 0, complete tensor-shape equality, identical input encoding, and exact recurrent-init equality across A–D.
5. **Single-shot intervention** — Preserve pre/post states; assert application count = 1, selected-token isolation, and pre-intervention equality with the clean forward.
6. **Identity checks** — Clamp-to-self and replay-to-self compare all routing keys, end-of-core checkpoints, trajectories, and logits.
7. **Engineering positive control** — Executable router-logit bias control on CPU fixtures (`run_engineering_positive_control`); no pretrained T008 run.
8. **Historical records** — Restored byte-for-byte from `9d1fcc6` (`execution_records/t007_r1/historical_restore.json`). Live policy corrections recorded under `execution_records/t007_r1/`.
9. **Retention dtype** — Archived T006 `D` is FP32; Path-C runtime operator is BF16 (`retention_dtype_note.json`).
10. **Negative regressions** — Tests cover incomplete coverage, non-unique/non-integer indices, invalid scores, geometry mismatches, and Path-C fail-closed checks.

## Explicit bans honored

No paid execution; no scientific dataset; no intervention batching; no H1–H3; no T008 pretrained validation.

## Evidence

- Code: `src/routerinterp/instrumentation/`, `src/routerinterp/runtime/{moe,layers,huginn}.py`
- Tests: `tests/test_t007.py`
- Artifacts: `execution_records/t007_r1/`
