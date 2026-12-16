# T010-A-R3 production lifecycle safety

**Status:** implemented for independent audit. GPU jobs were not launched.  
**Baseline:** `d026e0eee36254889a5f99badafea554f7fb6c4b`  
**Expenditure:** `$0`.

## Corrections

1. The Modal app ID is registered with the independent monitor after app creation and before function submission. The smoke aggregate watchdog is 910 seconds.
2. Cancellation remains effective when submission fails after app creation.
3. Success requires a verified terminal Modal state and a matching app ID.
4. Estimated cost, authorization ledger consumption, and platform billing are recorded separately. Unavailable billing is marked explicitly.
5. The independent monitor stops after verified termination.
6. Completeness verification checks all recurrent iterations, pretrained 1,536-dimensional vectors, and manifest checksums.
7. Failure paths, including failed termination and timeout, are tested with mocked Modal services.

The proposed `$1` smoke ceiling, locked numerical policy, and historical evidence are preserved. The full extraction run remains disabled.

## Out of scope

No GPU jobs. No sealed test access. No direction estimation. No T011.
