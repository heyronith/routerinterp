# T010-A-R1 pretrained extraction readiness

**Status:** implemented for independent audit. GPU jobs were not launched.  
**Baseline:** `d3a9e8e5babff78e77f0a40294aac3a78bf47202`  
**Expenditure:** `$0`.

## Corrections

1. Checkpoint/resume identity is bound to model revision, checkpoint hash, tokenizer revision, dataset hash, extraction policy, and record text hashes.
2. Artifact and checkpoint writes are atomic. Non-finite activation values are rejected.
3. Discovery partition and pool checks run at catalog load, `extract_one`, `extract_pool`, and `extract_discovery_partitions`.
4. NRC VAD lexicon checksums are verified before the lexicon is used. Missing lexicon values remain explicit.
5. The Modal pretrained extraction runner is implemented with fail-closed authorization, aggregate runtime limits, cancellation controls, and measured-expenditure logging.
6. Extraction places tokens on the model device, runs under inference mode, uses the BOS-without-EOS special-token policy for pretrained encoding, and verifies the pretrained checkpoint.
7. Smoke-test sampling includes desperation, relaxation, calmness, anxiety, and two denoising neutrals.
8. The smoke-test resource envelope includes startup, CPU, memory, GPU, and storage.
9. Historical T010-A evidence is preserved. The full extraction run remains disabled.

## Out of scope

No GPU jobs. No sealed test access. No direction estimation. No T011.
