# T010-R7 GPU smoke gate

**Baseline:** `924f0fe7fe19e0ccd9018b3b18bbf54d5e5c5e5d`  
**CPU integration:** passed  
**Outcome:** GPU smoke was not launched. Scientific pretrained-extraction acceptance criteria were not evaluated on GPU.

## Gate result

CPU integration passed, then the GPU smoke gate refused launch for these recorded reasons:

1. T010-R7 GPU paid execution is not authorized.
2. No T010-R7 GPU authorization row is registered.
3. `T010-R6-pretrained-extraction-smoke` is already consumed; automatic retry is forbidden.
4. Remaining `$4` cumulative headroom is `$0.7777296`, which cannot cover the smoke envelope `$0.8055676`.

Ledger consume remains original + R2 + R4 + R6 = `$3.2222704`. The ledger was not reset. No GPU app was created. Activation vectors extracted: `0`.

## Restrictions honored

No automatic retry. Full extraction remains disabled. Sealed test narratives were not opened. T011 was not started. Historical T010 through T010-R6 evidence trees were not rewritten.

## Status

Stop for independent audit.
