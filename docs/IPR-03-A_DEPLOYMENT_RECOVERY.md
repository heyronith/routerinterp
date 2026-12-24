# T013–T016 — Deployment recovery

**Baseline:** `2da9b16e4bdb939b5fd15449bfaeb19af5afad41`  
**Paid execution:** off. Stop for research-lead verification of the production package.

The failed launch packaged 11 of 217 canonical-direction files. The Modal image and isolated replica now share one authoritative packaging manifest. That manifest includes all 216 canonical manifest-listed artifacts, the manifest itself, and every transitive runtime dependency. Paths, sizes and SHA-256 hashes are verified. Sealed-test data and authorization secrets are excluded.

The isolated replica is built only from that manifest. Production dependency-loading and authentication run inside the replica with original-repository fallback prohibited. Missing or corrupted required artifacts are rejected before launch. Dependency authentication runs before GPU model loading.

Supervision detaches from the local terminal, preserves durable invocation identity and monitoring state, and can resume monitoring without spawning a replacement. Recovery uses distinct invocation identities `IPR-03-A-exploratory-pilot-recovery-gpu_0000` through `0005` and shares the original campaign ledger without resetting the settled FAIL record. Recovery outputs are written under `execution_records/ipr_03_a/recovery/`. The original FAIL archive remains in `execution_records/ipr_03_a/production/`.

The original FAIL integrity outcome and `$0.051539` expenditure remain archived. Scientific parameters are unchanged. No paid relaunch is authorized by this task.
