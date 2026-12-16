# T010-A representation extraction implementation

**Status:** T010-A implementation record. T010-A-R1 readiness corrections are in `docs/T010_A_R1_READINESS.md`. T010-A-R2 executable runner is in `docs/T010_A_R2_RUNNER.md`. T010-A-R3 lifecycle safety is in `docs/T010_A_R3_LIFECYCLE.md`. Pretrained extraction is **not executed**.  
**Baseline:** `32607af924125331b89025ab18fbf09e06437ad8`  
**Expenditure:** `$0`. GPU jobs were not launched.

## Scope

Discovery-only extraction infrastructure for:

- 840 primary discovery narratives
- 120 denoising neutrals, stored in a separate artifact partition

Validation narratives and sealed test narratives are refused. Representation directions are not estimated. T011 is not started.

## Capture

- Site: carried state at the end of recurrent-core physical layer 19.
- Timing: after the recurrent core of each iteration, before the next input reinjection.
- Iterations: `0 .. loop_times-1` (8 on Huginn-500B).
- Token policy: last token of the untruncated sequence, with explicit `token_index`, `seq_len`, and `n_tokens`.
- Silent truncation is forbidden. Sequences longer than `max_positions` fail closed.
- Full activation dumps are not written. Last-token vectors and hashes are retained.

CPU fixtures use the analogous site `loop_end_layer - 1`. They remain separate from pretrained Path-C execution.

## Runtime policy

Locked policy `ITR-01-R3-path-C-locked`: Path C, BF16, B=1, row 0, pinned Huginn revision, checkpoint verification. Pretrained launch remains fail-closed while authorized expenditure is `$0`.

## Artifacts

- Canonical JSON with sorted keys
- Per-record SHA-256
- Manifest `record_ids` aligned to stacked last-token order
- Checkpoint/resume keyed by `record_id`; hash mismatch fails closed
- Primary and denoising directories are never mixed

## Covariates

Narrative-level lexical statistics, leak-term hits, perspective, dialogue flags, and NRC VAD v2.1 word-level means/coverage. Missing lexicon values are recorded as `null` with `vad_missing=true`. Values are not imputed.

## Smoke test and cost

A small pretrained smoke plan is prepared in `execution_records/t010_a/smoke_plan.json` and is not executed. The full-run cost estimate is updated from T008-B hooked L40S throughput. The proposed ceilings are not authorization.

## Out of scope

No GPU jobs. No sealed test access. No direction estimation. No T011.
