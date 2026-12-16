# T010-A-R2 executable Modal runner

**Status:** T010-A-R2 implementation record. T010-A-R3 lifecycle safety is in `docs/T010_A_R3_LIFECYCLE.md`. GPU jobs were not launched.  
**Baseline:** `27f121af8aabbc1e4ed85f47f219d3cc3a43a2c8`  
**Expenditure:** `$0`.

## Corrections

1. Modal submission and the remote extraction body now execute after authorization, using the T008 detached lifecycle.
2. The remote body loads the verified pretrained checkpoint and pinned tokenizer, runs the six-narrative smoke sample, and persists extraction artifacts.
3. Authorization, watchdog, cancellation, and expenditure reporting are connected to the execution lifecycle.
4. The authorized branch is demonstrated with mocked Modal services and CPU fixtures. Remote submission does not occur.
5. Proposed smoke runtime is 600 seconds. The complete resource envelope is recalculated against a proposed `$1` ceiling.
6. Pretrained extraction refuses caller-supplied lexicons. VAD provenance and execution configuration are bound to checkpoint identity.
7. Artifact completeness, finite values, reproducibility, and record alignment are verified.
8. The full extraction run remains disabled. Historical T010-A and T010-A-R1 evidence is preserved.

## Out of scope

No GPU jobs. No sealed test access. No direction estimation. No T011.
