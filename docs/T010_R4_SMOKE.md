# T010-R4 pretrained smoke execution

**Status:** authorized for one smoke run.  
**Baseline:** `526e20848e1d935da33d30d19393807f3215a33b`  
**Cumulative planning budget:** `$3`.

T010-R4 registers `T010-R4-pretrained-extraction-smoke` without resetting the original T010 or T010-R2 ledger consumes. The execution entry point uses that run ID and attempt-specific monitor, volume, and evidence directories.

Before submission, existing CPU-fixture extraction artifacts are written, uploaded to the attempt-specific retrieval path, downloaded, and checksum-verified. Non-compute production preflight then runs. One pretrained smoke execution is authorized.

Historical T010, T010-R1, T010-R2, and T010-R3 evidence remains unchanged. The six predetermined narratives, locked Path C policy, and scientific acceptance criteria are unchanged.
