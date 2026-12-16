# T010-A-R1 pretrained extraction readiness

Checkpoint/resume identity is bound to model revision, checkpoint
hash, tokenizer revision, dataset hash, extraction policy, and
record text hashes. Artifact writes are atomic. Non-finite
activations are rejected. Discovery partition and pool checks run
at every extraction entry point. NRC VAD lexicon checksums are
verified before use.

The Modal pretrained extraction runner is implemented with
fail-closed authorization, runtime limits, cancellation controls,
and measured-expenditure logging. GPU jobs were not launched.
The full extraction run remains disabled.

Historical T010-A evidence is preserved. Sealed test narratives
were not accessed. Representation directions were not estimated.
T011 was not started.

Authorized expenditure: `$0.00`.
Baseline: `d3a9e8e5babff78e77f0a40294aac3a78bf47202`.

Stop for independent audit.
