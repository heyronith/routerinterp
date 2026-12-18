# T011-R2-A-R1 — Final execution readiness

**Baseline:** `38cb720874a2dc29ba2e70af9c9e52d7b2a7672f`  
**Budget:** `$0` (local implementation and testing only)  
**Non-goals:** No remote execution, GPU allocation, permutation reruns,
sealed-test access, or T012.

## Defects corrected

1. Directions and projections for all three prescribed contrasts and all eight
   iterations, with contrast-specific sample masks.
2. Tie-aware Spearman (average ranks).
3. Documented aggregation rules plus a unified pass/fail/inconclusive decision.
4. Historical reproducibility requires both primary constructs (desperation and
   relaxation) individually; aggregate medians cannot conceal failures.
5. Frozen T011-R1 direction projection diagnostics restored (reporting-only).
6. Modal Path-C extraction entrypoint with independent A/B lifecycles and pinned
   model configuration (`execute_modal.py`, `modal_jobs/t011_r2_runtime.py`).
7. Runtime identity verified against pins; missing/non-finite budget inputs
   rejected.
8. Regression coverage for category-specific corruption, ties, missing
   contrasts, incorrect masks, and historical-session strata.
9. End-to-end mocked 120-record pipeline.

## Retained

- Existing 120-record pilot (`sample_pilot.json`) unchanged.
- Prior planning and protocol evidence under `execution_records/t011_r2/`.
- Proposed `$1.69` execution ceiling (not authorized).

## Evidence

`execution_records/t011_r2/readiness/`

Stop for independent audit. Do not start GPU execution or T012.
