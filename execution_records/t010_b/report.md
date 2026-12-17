# T010-B full discovery representation extraction

**Baseline:** `a3c6a683d94af9c55ab1402b307c7ece729250e1`  
**Authorization/implementation commits:** `0fc8820f26d6603bbb62f308de218a4f39016406`, then CI catalog skip `8bd3536a730f13a103c48f92e30278183028f361`  
**Execution commit:** `8bd3536a730f13a103c48f92e30278183028f361`  
**Run ID:** `T010-B-pretrained-extraction-full`  
**Attempt ID:** `08f3c1cd597647c8b6b7f635e10e4993`  
**Outcome:** One authorized full extraction started on the R8 pretrained Path-C pipeline and persisted 590 of 840 primary discovery records. The independent monitor cancelled the Modal app at the historical 910-second smoke deadline. Scientific acceptance criteria were not met. No automatic retry was performed.

## Authorization and ledger

A fresh T010-B authorization row was registered without resetting historical consumes. Before launch, the original T010 consume of `$0.8055676`, the T010-R2 consume of `$0.8055676`, the T010-R4 consume of `$0.8055676`, the T010-R6 consume of `$0.8055676`, and the T010-R8 consume of `$0.8055676` remained present. Prior cumulative ledger consume was `$4.027838`.

The researcher authorized this full extraction. The T010-B planning envelope was sized from measured R8 throughput (`36.363159196148175` tokens/s, `1012` tokens, extraction elapsed `27.830365193` s). Projected full extraction plus R8 reproduction was `4480.688796073` s, inside the authorized `7200` s function runtime. Billable/watchdog envelope was `7510` s totaling `$5.8503436`. The T010-B row maximum budget was `$7.00`. The cumulative planning ceiling was `$12.00`.

Frozen discovery hashes were verified before launch. Observed `development_hash` `61d0e0e0a40914ef4faa18cfa042866ea05880344739c35dcdb5e4d9067f22a1` and `denoising_hash` `48944f4796088f66aa042bd2af83082e31c34823c20174132432da279f039460` matched the locked pins. Validation rows were hashed only to recompute `development_hash`. Validation narratives were not extracted. Sealed test narratives were not opened; `test_hash` and `primary_dataset_hash` remained recorded pins.

Non-compute preflight passed on a clean tree at `8bd3536a730f13a103c48f92e30278183028f361`. Authorization for `T010-B-pretrained-extraction-full` was consumed at `$5.8503436`. Cumulative ledger consume is `$9.8781816`, within the `$12` planning budget. Historical consumes were preserved. The ledger was not reset.

## Retrieval and submission

Fixture artifacts were uploaded, downloaded, and checksum-verified. Retrieval did not execute a GPU job.

Detached app `ap-0wtdQdqS22N2UB7ufSj9fu` was created with the full-run resource specification: L40S, CPU `8.0`, memory `49152` MiB, timeout `7200`, startup timeout `300`, retries `0`, max containers `1`, scaledown window `10`. Function call `fc-01MA11Q495Y52SSKWAT0Z39RBH` was spawned. Lifecycle watchdog seconds were `7510`. The launcher inflight record requested a `7510` s aggregate watchdog. Configured pinned image ID remains `im-9L567yuhHDNcr53kiOtBEC`. Runtime logs show overlay images built by attaching current source to the existing image.

The detached monitor process loaded `default_operation_limits()` at start, including `t010_pretrained_extraction_smoke: 910.0`. `IndependentExtractionMonitor.start` then wrote `monitor_limits.json` with the full-run `7510` s limit. `run_monitor_loop` does not reread that file. Live `monitor_state.json` therefore records limits of `910.0` for `t010_pretrained_extraction_smoke`. At `2026-12-17T04:01:24Z` the monitor logged `deadline_breach op=t010_pretrained_extraction_smoke elapsed=911.1 limit=910.0` and issued `app.stop`. Modal logs record `Stopping app - user stopped from SDK` and `Runner terminated`. `FunctionCall.get` returned `RemoteError('')`. Captured Modal logs contain no Python traceback.

## Recovered artifacts

Volume listing after termination showed only `extraction/primary`. The denoising-neutral pool, `remote_payload.json`, and both pool manifests were absent. Downloaded primary storage was `71055491` bytes across `591` files: `590` record JSON files plus `checkpoint.json`. Checkpoint identity is bound to the pinned checkpoint `checkpoint_0119210`, hub revision `f1321d5272a11348d5093ad7ab1d310eb9de2e11`, manifest SHA-256 `9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421`, BF16 Path C, B=1, physical layer 19, pre-reinjection capture, tokenizer SHA-256 `e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944`, and verified NRC VAD lexicon SHA-256 `42c718817fc91d5c133581b24b0bb31d2b14a0b16edb19bc6ce6ab70343e5a45`. The checkpoint completed list contains `590` primary IDs and is not marked terminated. The recovered IDs are exactly the first `590` sorted primary discovery catalog IDs, ending at `ep-discovery-frustration-ec0770c9-1d7618b9c81e`. The next unfinished primary ID is `ep-discovery-frustration-eca203e3-022e029bebfd`.

Independent inspection of the recovered primary artifacts found:

| Criterion | Result |
| --- | --- |
| Exactly 960 unique discovery records | Not met. Recovered unique records: `590` primary, `0` denoising |
| Exactly 7,680 activation vectors of dimension 1,536 | Not met. Recovered vectors: `4720`. All recovered vectors have dimension `1536` |
| All 11,796,480 activation values finite | Not met. Recovered values: `7249920`. Non-finite recovered values: `0` |
| Complete record, token and recurrence alignment | Observed alignment holds on recovered primary artifacts: eight recurrences `0..7`, last-token index aligned, physical layer 19, pre-reinjection geometry verified. Full-run alignment is incomplete because 250 primary records and all 120 denoising records are missing |
| Verified artifact and manifest checksums | Canonical JSON round-trip and recomputed last-token SHA-256 values passed on recovered records. Manifests were not written, so `verify_extraction_output` failed with `missing manifest` |
| Verified NRC VAD covariates and explicit missingness | Local lexicon verification passed. Recovered primary records: `n_vad_missing=0`, `imputed=0`. Denoising VAD reporting is incomplete because that pool was not extracted. No imputation was applied |
| Reproduce the six R8 smoke narratives | Three recovered primary smoke artifacts matched archived R8 last-token hashes, full-state hashes, token counts, and file SHA-256 values: anxiety, calmness, and desperation. Relaxation and both denoising neutrals were not present |
| Throughput, memory, runtime, storage, billing | Remote payload was not written, so extraction elapsed time, tokens/s, and peak GPU memory were not recovered. Recovered primary token count is `103183`. Artifact storage `71055491` bytes. Lifecycle wall time `952.1766586659942` s |
| Modal application termination | Verified `STOPPED` for `ap-0wtdQdqS22N2UB7ufSj9fu` |

Recovered R8 primary artifact SHA-256 values match the archived R8 files:

- `ep-discovery-anxiety-11ddec92-014925bd0109`: `4fc8c2f30b6a96157d54b7e09d2705b67ca5656fdfefd71f8ba56baabb780d07`
- `ep-discovery-calmness-11ddec92-03c3ccdaea2f`: `90dcecf04583701eca39a902c78f4627e299c99c982097674e7f3d416863cf80`
- `ep-discovery-desperation-11ddec92-0c6f837bacf8`: `b8d1b1de56e5f5dcf1e9040544e1c3e9c0cc4a671ffac8bca270f309ca756da5`

`ep-discovery-relaxation-11ddec92-1109482ac003` sorts after the cancelled prefix and was not extracted. Direction estimation was not performed.

## Termination, monitor, billing

Independent `modal app info` reports app `ap-0wtdQdqS22N2UB7ufSj9fu` stopped, with function `t010_extraction_orchestrator` on one L40S. Lifecycle termination verification is `STOPPED` with matching app ID. The independent monitor stopped after verified termination. Historical R8 app `ap-bIb9FmZq3y5MKWjlzVe02J`, R7 CPU app `ap-AYa487KslVJdxXvUff5qlC`, and R6 app `ap-kyhW5hqIvsQQmbOKYSwY43` remain stopped.

Immediate Modal billing at job completion reported platform billing `$0.67586777`, including L40S, CPU, and Memory across the `03:00` and partial `04:00` UTC intervals. A later billing recheck reports T010-B platform billing `$0.70210008`. Ledger consume is not platform billing. Historical T010 app billing remains unavailable. R4 platform billing remains `$0.02364569`. R6 platform billing remains `$0.02273997`. R7 CPU later billing remains `$0.00094989`. R8 platform billing remains `$0.02709309`.

## Restrictions honored

No automatic retry. Validation narratives were not extracted. Sealed test narratives were not opened. Direction estimation and T011 were not started. Historical T010 through T010-R8 evidence trees were not rewritten.

## Status

Stop for independent audit. Scientific acceptance was not met.
