# T010-B-R1 resume of full discovery representation extraction

**Baseline:** `a702058328c6b1e47325adbc477249584db101fa`  
**Authorization/implementation commit:** `256b6e269f0c470af5050fc30c227b981c83f789`  
**Execution commit:** `256b6e269f0c470af5050fc30c227b981c83f789`  
**Run ID:** `T010-B-R1-pretrained-extraction-resume`  
**Attempt ID:** `8f6b29e3d1074fd3b9b917b284687efd`  
**Outcome:** One authorized recovery launch resumed the interrupted T010-B extraction from the validated 590-record primary checkpoint. The remaining 250 primary and 120 denoising-neutral narratives were extracted. Original T010-B acceptance criteria were met. No automatic retry was performed.

## Authorization, recovered artifacts, and ledger

A fresh T010-B-R1 authorization row was registered without resetting historical consumes. Before launch, the original T010 consume of `$0.8055676`, T010-R2 `$0.8055676`, T010-R4 `$0.8055676`, T010-R6 `$0.8055676`, T010-R8 `$0.8055676`, and T010-B `$5.8503436` remained present. Prior cumulative ledger consume was `$9.8781816`. The T010-B run ID `T010-B-pretrained-extraction-full` was not reused.

The T010-B-R1 planning envelope reused the authorized 7200-second function runtime and 7510-second aggregate watchdog. The billable envelope totals `$5.8503436`. The T010-B-R1 row maximum budget is `$7.00`. The cumulative planning ceiling is `$16.00`. Remaining-work projection from the 590 recovered primary artifacts was `1807.3232497854299` s, inside the 7200-second envelope.

Frozen discovery hashes were verified before launch. Observed `development_hash` `61d0e0e0a40914ef4faa18cfa042866ea05880344739c35dcdb5e4d9067f22a1` and `denoising_hash` `48944f4796088f66aa042bd2af83082e31c34823c20174132432da279f039460` matched the locked pins. Validation rows were hashed only to recompute `development_hash`. Validation narratives were not extracted. Sealed test narratives were not opened; `test_hash` and `primary_dataset_hash` remained recorded pins.

The 590 recovered primary artifacts under `execution_records/t010_b/artifacts/extraction/primary/` were verified before reuse. The recovered IDs are exactly the first 590 sorted primary discovery catalog IDs, ending at `ep-discovery-frustration-ec0770c9-1d7618b9c81e`. Checkpoint checksums, identity binding, capture geometry, last-token SHA-256 values, and finite values all passed. Recovered primary counts were 4720 vectors, 7,249,920 finite values, and 103183 tokens. Original T010-B checkpoint SHA-256 remained `0256928aa66a56131f05d941f41e30e1cdfb6d7a6bcef8abaff912da77d320eb`. Those original artifacts were not overwritten.

Non-compute preflight passed on a clean tree at `256b6e269f0c470af5050fc30c227b981c83f789`. A real detached monitor subprocess was started and live `monitor_state.json` reported `t010_pretrained_extraction_smoke: 7510.0` before GPU execution. Authorization for `T010-B-R1-pretrained-extraction-resume` was consumed at `$5.8503436`. Cumulative ledger consume is `$15.7285252`, within the `$16` planning budget. Historical consumes were preserved. The ledger was not reset.

## Monitor, retrieval, and submission

`start_detached()` now serializes the intended watchdog limits into the live monitor subprocess command before `Popen`. Writing `monitor_limits.json` after launch is evidence only. Preflight live-monitor verification used a real subprocess, not a mocked monitor. The recovery launch monitor likewise recorded limits of `7510.0` for `t010_pretrained_extraction_smoke`, `pretrained_extraction_smoke`, and `pretrained_extraction_full`. There were no deadline breaches or cancellations. The monitor stopped after verified app termination at `2026-12-17T04:38:38Z`.

Fixture artifacts were uploaded, downloaded, and checksum-verified. Retrieval did not execute a GPU job. Verified recovered primary artifacts were staged onto the new attempt volume path `t010/attempts/8f6b29e3d1074fd3b9b917b284687efd/extraction/primary`. The original T010-B volume attempt `t010/attempts/08f3c1cd597647c8b6b7f635e10e4993/extraction/primary` was not overwritten.

Detached app `ap-olkhzl0H73jqnWuVdvAuiv` was created with the full-run resource specification: L40S, CPU `8.0`, memory `49152` MiB, timeout `7200`, startup timeout `300`, retries `0`, max containers `1`, scaledown window `10`. Function call `fc-01MA143VRMTCSSWCQJPSG5YK46` was spawned. Lifecycle watchdog seconds were `7510`. Configured pinned image ID remains `im-9L567yuhHDNcr53kiOtBEC`. Runtime logs show overlay images built by attaching current source to the existing image. Captured Modal logs contain no Python traceback. The function completed and the lifecycle stopped the app from the SDK.

## Acceptance

Volume listing after termination showed `extraction/primary`, `extraction/denoising_neutral`, and `remote_payload.json`. Downloaded artifact storage was `115589736` bytes. Primary pool storage contains 840 record JSON files plus `checkpoint.json` and `manifest.json`. Denoising-neutral storage contains 120 record JSON files plus `checkpoint.json` and `manifest.json`.

Resume reused the 590 verified primary records: primary `n_resumed=590`, `n_written=250`. Denoising `n_resumed=0`, `n_written=120`. Independent comparison of the 590 recovered primary file SHA-256 values against the original T010-B artifacts matched exactly.

Independent inspection of the completed artifacts found:

| Criterion | Result |
| --- | --- |
| Exactly 960 unique discovery records | Met. Unique records: `840` primary, `120` denoising |
| Exactly 7,680 activation vectors of dimension 1,536 | Met. Vectors: `7680`. All vectors have dimension `1536` |
| All 11,796,480 activation values finite | Met. Values: `11796480`. Non-finite values: `0` |
| Complete record, token and recurrence alignment | Met. Eight recurrences `0..7`, last-token index aligned, physical layer 19, pre-reinjection geometry verified |
| Verified artifact and manifest checksums | Met. Primary manifest SHA-256 `d2d9582edced7a8db65e3da5169ec4c59f629c73168f9f0b807bcb457c7db581`. Denoising manifest SHA-256 `39cfde973265536a44395fc5b873db05a9a3b72bc2badaab48f4d64cff837c09`. Canonical JSON round-trip and recomputed last-token SHA-256 values passed for all 7680 vectors |
| Verified NRC VAD covariates and explicit missingness | Met. Local lexicon verification passed. `n_vad_missing=0`, `imputed=0`. No imputation was applied |
| Reproduce the six R8 smoke narratives | Met. All six archived R8 artifacts matched last-token hashes, full-state hashes, token counts, and file SHA-256 values |
| Throughput, memory, runtime, storage, billing | Extraction elapsed `617.431893029` s. Reported metrics token count `162705` includes resumed records. Newly extracted records contain `59522` tokens. Reported `tokens_per_sec` `263.5189432826366` uses the catalog token total over elapsed time and therefore counts resumed tokens that were not recomputed. Peak GPU memory `16.75371265411377` GiB. Artifact storage `115589736` bytes |
| Modal application termination | Verified `STOPPED` for `ap-olkhzl0H73jqnWuVdvAuiv` |

Recovered and newly extracted R8 artifact SHA-256 values match the archived R8 files:

- `ep-discovery-anxiety-11ddec92-014925bd0109`: `4fc8c2f30b6a96157d54b7e09d2705b67ca5656fdfefd71f8ba56baabb780d07`
- `ep-discovery-calmness-11ddec92-03c3ccdaea2f`: `90dcecf04583701eca39a902c78f4627e299c99c982097674e7f3d416863cf80`
- `ep-discovery-desperation-11ddec92-0c6f837bacf8`: `b8d1b1de56e5f5dcf1e9040544e1c3e9c0cc4a671ffac8bca270f309ca756da5`
- `ep-discovery-relaxation-11ddec92-1109482ac003`: `ff57052d9be7ad915976ad8e19ee4e756bbae758eddf20ca6997e132f91fa069`
- `ep-discovery-neutral-11ddec92-506e85b33302`: `284823afa452d559a0aaa63cf4d3228314c9b6155d095d7f6513d2fce48322e4`
- `ep-discovery-neutral-11ddec92-54cda25decba`: `604843e4e9065cdb0c700d69e78bfe85fb6e1dc944f051a7926c1dd0a8c5c9af`

Direction estimation was not performed.

## Termination, monitor, billing

Independent `modal app info` reports app `ap-olkhzl0H73jqnWuVdvAuiv` stopped, with function `t010_extraction_orchestrator` on one L40S. Lifecycle termination verification is `STOPPED` with matching app ID. The independent monitor stopped after verified termination. Historical T010-B app `ap-0wtdQdqS22N2UB7ufSj9fu`, R8 app `ap-bIb9FmZq3y5MKWjlzVe02J`, R7 CPU app `ap-AYa487KslVJdxXvUff5qlC`, and R6 app `ap-kyhW5hqIvsQQmbOKYSwY43` remain stopped.

Immediate Modal billing at job completion reported T010-B-R1 platform billing `$0.4434424`, including L40S, CPU, and Memory in the `04:00` UTC interval. A later billing recheck reports T010-B-R1 platform billing `$0.47555393`. Ledger consume is not platform billing. Historical T010-B later billing remains `$0.70210008`. Historical T010 app billing remains unavailable. R4 platform billing remains `$0.02364569`. R6 platform billing remains `$0.02273997`. R7 CPU later billing remains `$0.00094989`. R8 platform billing remains `$0.02709309`.

## Restrictions honored

No automatic retry. Validation narratives were not extracted. Sealed test narratives were not opened. Direction estimation and T011 were not started. Historical T010 through T010-B evidence trees were not rewritten. The 590 recovered T010-B artifacts and their checkpoint were preserved.

## Status

Stop for independent audit. Scientific acceptance was met.
