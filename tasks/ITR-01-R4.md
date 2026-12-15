# ITR-01-R4 — Full Behavioral Revalidation

**Baseline:** `02b903dc53f03087550c3767f3d24299f44c7733`  
**Authorization:** combined campaign maximum **$10**. Recalculate envelope before launch; stop for expenditure approval if projected cost exceeds $10. No stock xLLM installation, differential rerun, automatic retry, threshold relaxation, or T006.

## Scope

1. Reuse S2-I full-benchmark execution infrastructure under the locked Path-C numerical policy.
2. Enforce Path C, BF16, exclusive SDPA FlashAttention, B=1, row 0, pinned checkpoint / PyTorch / L40S.
3. CPU-only remote preflight of staged inputs and dependencies before any GPU allocation.
4. Full HellaSwag validation (10,042 items).
5. Full paired ARC-Easy evaluation (2,376 items), natural and frozen routing.
6. Preserve S2-I scoring protocols and acceptance thresholds (HS 54.1–56.1%; ARC Δ −11.1 to −8.1 pp).
7. Archive per-item NLLs/preds/labels, paired statistics, CIs, checkpoint hashes, provenance.
8. Incremental durable checkpoints, detached execution, monitoring, verified termination.
9. Ruff + full pytest; green GitHub CI.

## Evidence

`execution_records/itr01_r4/`
