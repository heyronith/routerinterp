# T010 pretrained extraction smoke test

**Status:** failed pending independent audit.  
**Baseline:** `69dfe4437914d1c4ba8e3dbd4513140cf20c3143`  
**Execution commit:** `36a70593ea9b8fb107d444d973a11957bd654e47`  
**Ceiling:** `$1.00`.

The smoke authorization was activated. Full extraction remained disabled. Preflight confirmed the complete envelope (`$0.8055676`), L40S, retries `0`, 600-second timeout, one container, and the 910-second watchdog.

The detached app `ap-6QgHwZbZK9Nlpm9n4zxAhA` was created and the independent monitor acknowledged that ID. Function submission then failed because the App was no longer running. No pretrained extraction function executed. No activation artifacts were produced.

Termination was verified against the original app ID. Platform billing for that ID was unavailable at query time. The ledger consumed the envelope estimate. No automatic retry occurred.

Evidence: `execution_records/t010/`.
