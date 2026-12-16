# T010-R2 pretrained smoke execution

**Baseline:** `dd217055ca3926253c2fdc03d7b08cd13fa9b6a7`  
**Execution commit:** `4d1f9309c8b644e10a14af0a08284ca270dc0ff3`  
**Run ID:** `T010-R2-pretrained-extraction-smoke`  
**Outcome:** failed before detached app creation. No automatic retry.

## Authorization and ledger

The original T010 smoke consume of `$0.8055676` for `T010-A-pretrained-extraction-smoke` was preserved. T010-R2 authorized one additional smoke run under the revised `$2` cumulative ceiling. Preflight passed: complete smoke envelope `$0.8055676`, retries `0`, L40S, 600 s timeout, 910 s watchdog, pinned image `im-9L567yuhHDNcr53kiOtBEC`, locked policy `ITR-01-R3-path-C-locked`. Projected cumulative ledger consume was `$1.6111352`. Platform billing for the failed original T010 app remained unavailable and was not treated as `$0`.

The R2 authorization was consumed at `$0.8055676`. Cumulative ledger consume is `$1.6111352`.

## Execution

`create_detached_app` hydrated the models volume and attempted to upload the verified NRC VAD lexicon. Modal rejected the upload because `/t010/nrc-vad/NRC-VAD-Lexicon-v2.1.txt` already existed from the original T010 attempt. Volume and local copies both hash to `42c718817fc91d5c133581b24b0bb31d2b14a0b16edb19bc6ce6ab70343e5a45`.

No R2 Modal app ID was created. No GPU function was spawned. `t010/extraction` is absent. Activation vectors extracted: `0`. Independent reproduction did not run.

## Termination, monitor, billing

The independent monitor reused a leftover tempfile directory from the original T010 launch and captured historical app ID `ap-6QgHwZbZK9Nlpm9n4zxAhA`. That ID is not an R2 app. As-executed summary files that attributed it to R2 are preserved separately and corrected here.

The local monitor process was stopped after the failed launch. The historical T010 app remains `STOPPED` with matching ID and zero tasks. Modal app list after the failed R2 launch contains no new T010 extraction app.

Platform billing still shows only the T008 apps for 2026-12-16. Billing for both the historical T010 app and this R2 attempt is unavailable. Unavailable billing is not reported as `$0`.

## Restrictions honored

No automatic retry. Full extraction remains disabled. Sealed test narratives were not opened. T011 was not started.

## Status

Stop for independent audit.
