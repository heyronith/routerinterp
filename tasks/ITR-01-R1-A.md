# ITR-01-R1-A — Differential Study Execution Readiness

**Baseline:** `355b9b2eee0f4e90f1311f5d4e29bcd9d7a5a690`  
**Authorization:** $0 preparation only. No GPU execution. No automatic retries. No T006.

## Scope

1. Executable path D (stock xLLM+FA2 feasibility; independent SDPA-FLASH fallback; not path C).
2. Path C forces `SDPBackend.FLASH_ATTENTION`; fail-closed; record backend evidence.
3. Pinned-tokenizer prompt lengths; bins 16/32/64/128/256 including 256.
4. Full differential harness: 112 sites, finite checks, TVD, margins, activations, outputs.
5. Executable 2× floor acceptance with exact-zero handling; `identical_batch_init` for B=1 vs B=2.
6. 500-item carryover study gates: ≥99% separately for HellaSwag, ARC natural, ARC frozen.
7. Cost recalculation from actual forwards, both scoring protocols, reference, overhead, startup.
8. Detached Modal prep with auth guards, checkpoints, monitor, verified termination (proposed).
9. Positive/negative acceptance-gate tests; Ruff + pytest.

## Constraints

- Preserve verified F1 and F5 evidence (`execution_records/itr01_r1/`); do not overwrite history.
- Do not relax acceptance criteria.
- Stop for independent audit after commit/push.

## Evidence

`execution_records/itr01_r1a/`
