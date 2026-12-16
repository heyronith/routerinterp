# T007-R2 — Final Instrumentation Corrections

**Baseline:** `c1fd066cded681bde2ef5de4f7e826aa1b0ed7be`  
**Authorization:** `$0` local only.

## Corrections

1. **Live Path-C enforcement** — Causal runtime policy inspects actual `CausalAttention` / `GroupRMSNorm` module settings, BF16 parameter placement, torch version pin, and checkpoint provenance. Configuration metadata alone is insufficient; cfg↔module discrepancies fail closed.
2. **Downstream positive control** — Engineering router-logit control measures end-of-core / trajectory hidden-state deltas. Under primary `indices_and_weights` clamp: A≡C (clean), B≡D (engineered), and B−C / D−A detect nonzero downstream representation effects.
3. **Zero-bias negative control** — Zero logit bias must leave downstream states unchanged. Predetermined control id/parameters preserved. Quantitative T008 acceptance criteria frozen in `T008_ACCEPTANCE_CRITERIA` (no pretrained T008 execution).
4. **Causal-pack acceptance** — Pack `ok` requires intervention application count, selected-token isolation, pre-intervention equality, and injection-equation verification across A–D.
5. **Historical evidence** — No rewrite of archived execution records; corrections documented under `execution_records/t007_r2/`.

## Explicit bans honored

No paid execution; no scientific dataset; no intervention batching; no H1–H3; no pretrained T008 execution.

## Evidence

- Code: `src/routerinterp/instrumentation/{geometry,positive_control,conditions}.py`
- Tests: `tests/test_t007.py`
- Artifacts: `execution_records/t007_r2/`
