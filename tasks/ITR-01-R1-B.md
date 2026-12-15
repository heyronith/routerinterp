# ITR-01-R1-B — Final Execution Integration

**Baseline:** `7b65409c2e8aeb7d287cf48a3b671f4959538956`  
**Authorization:** $0 preparation. No paid execution. No automatic retries. No T006.

## Scope

1. Replace Modal placeholder with complete differential study (checkpoint load, paths A–D, scoring/persistence, monitor, termination guards).
2. Investigate stock xLLM+FA2 on intended Modal environment via pinned specs (local CPU failure not dispositive); no paid build / no FA3.
3. Document shared numerical dependencies of paths C and D (no false kernel-independence claims).
4. Enforce routing-key coverage, finite checks, identical recurrent init, matched token denominators in floor pipeline.
5. Per-layer activation comparisons.
6. Fix CI tokenizer dependency without weakening coverage.
7. CPU fixture e2e orchestration with simulated checkpoint recovery and failure handling.
8. Confirm GitHub CI green.

## Evidence

`execution_records/itr01_r1b/`
