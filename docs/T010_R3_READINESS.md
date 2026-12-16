# T010-R3 execution readiness correction

**Status:** implemented for independent audit.  
**Baseline:** `09cbb25b59ab5394b0dd0c3e4a4fc2f55ad701d5`  
**Additional paid execution:** not authorized.

T010-R2 consumed its run authorization and then failed because lexicon upload was not idempotent. Authorization was consumed before that non-compute check. Monitor files, extraction output, and evidence were also shared across attempts.

T010-R3 reuses a remote NRC lexicon only when its SHA-256 matches the pinned local file, and rejects a mismatched remote file. Monitor directories, volume extraction outputs, and evidence paths are keyed by a unique execution-attempt ID. Non-compute production preflight runs before any authorization consume.

Live non-compute inspection of workspace `ronithworks` confirmed Modal SDK `1.7.0`, volume `routerinterp-models`, the pinned checkpoint and tokenizer, matching remote lexicon checksum, and pinned image `im-9L567yuhHDNcr53kiOtBEC`. Historical T010, T010-R1, and T010-R2 billing and ledger records remain unchanged. The six predetermined narratives, locked numerical policy, and scientific acceptance criteria are unchanged.
