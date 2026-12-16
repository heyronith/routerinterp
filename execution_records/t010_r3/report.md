# T010-R3 execution readiness correction

**Baseline:** `09cbb25b59ab5394b0dd0c3e4a4fc2f55ad701d5`  
**Additional paid execution:** not authorized.  
**Outcome:** non-compute readiness correction completed. No GPU job.

## Corrections

Lexicon staging reuses `/t010/nrc-vad/NRC-VAD-Lexicon-v2.1.txt` when the remote SHA-256 matches `42c718817fc91d5c133581b24b0bb31d2b14a0b16edb19bc6ce6ab70343e5a45`. A mismatched remote file is rejected and is not overwritten.

Monitor directories, volume extraction outputs, and evidence paths are keyed by a unique execution-attempt ID. The production launch path no longer uses the shared tempfile monitor directory or `t010/extraction`.

Non-compute production preflight now runs before authorization consume. T010-R3 itself did not consume either historical smoke run ID.

## Live Modal inspection

Workspace `ronithworks`. Modal SDK `1.7.0`. Volume `routerinterp-models` is present. Checkpoint files under `moe_huginn/500b` are present, including four safetensor shards. Volume `tokenizer.json` SHA-256 is `e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944`. Pinned image `im-9L567yuhHDNcr53kiOtBEC` resolves. The remote NRC lexicon exists and matches the local checksum, so a later authorized staging would reuse it.

Volume listing of `t010` contains `t010/nrc-vad` only. A separate listing found neither `t010/extraction` nor `t010/attempts`. The leftover shared tempfile monitor directory still exists and is no longer used by new attempts.

Inspection-time app list recorded historical T010 app `ap-6QgHwZbZK9Nlpm9n4zxAhA` as stopped. A later `modal app list --json` query returned an empty array. Direct app info still reports that historical app `STOPPED`, with matching ID and original stop time. No new T010 extraction app was created.

## Ledger and billing

Live ledger still contains both historical consumes: original smoke `$0.8055676` and R2 `$0.8055676`, cumulative `$1.6111352`. Preflight did not mutate the ledger.

Today's Modal billing report still lists only the T008 apps `ap-VYgQyYMm4tiQn2nQqDWiza` and `ap-hTY7REq7GhngXzYRSvp0A2`. Platform billing for the historical T010 app and the failed R2 attempt remains unavailable. Unavailable billing is not reported as `$0`. Historical T010, T010-R1, and T010-R2 evidence trees were not rewritten.

## Scientific criteria

Locked policy `ITR-01-R3-path-C-locked` is unchanged: BF16, batch size 1, row 0, L40S, physical layer 19, 8 recurrences, discovery-only, sealed test forbidden. The six predetermined smoke narratives and 48-vector acceptance criterion remain in force. Full extraction remains disabled. T011 was not started.

## Status

Stop for independent audit.
