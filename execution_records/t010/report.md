# T010 pretrained extraction smoke test

**Status:** failed. Scientific acceptance criteria were not met.  
**Baseline:** `69dfe4437914d1c4ba8e3dbd4513140cf20c3143`  
**Execution commit:** `36a70593ea9b8fb107d444d973a11957bd654e47`  
**Authorized ceiling:** `$1.00`  
**Automatic retry:** none.

## What ran

Preflight verified a clean SHA, the `$0.8055676` smoke envelope, retries `0`, timeout `600`, one L40S container, and a 910-second watchdog. The leaked ledger consume from earlier evidence generation was restored because no T010 GPU execution record existed.

The detached Modal app `ap-6QgHwZbZK9Nlpm9n4zxAhA` was created. The independent monitor acknowledged that registered app ID. `Function.spawn` then failed because the App context was no longer running. The extraction function never started. No activation vectors were written.

## Termination and spend

Independent termination verification against the original app ID reported `STOPPED` with a matching evidence ID. Platform billing for this app ID was unavailable at query time and is not reported as `$0`. The authorization ledger consumed the `$0.8055676` envelope estimate.

## Acceptance

The six predetermined discovery narratives were not extracted. The 48 activation vectors were not produced. Geometry, pre-reinjection alignment, finite values, token alignment, checksums, and deterministic reproduction were not measured on pretrained artifacts. Full extraction remained disabled. Sealed test narratives were not opened. Direction estimation and T011 were not started.

Stop for independent audit.
