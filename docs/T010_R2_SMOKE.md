# T010-R2 pretrained smoke execution

**Status:** one additional smoke execution attempted; launch failed before detached app creation. No automatic retry.  
**Baseline:** `dd217055ca3926253c2fdc03d7b08cd13fa9b6a7`  
**Revised cumulative ceiling:** `$2`.

The original smoke run ID `T010-A-pretrained-extraction-smoke` remains consumed on the authorization ledger. T010-R2 uses a fresh run ID, `T010-R2-pretrained-extraction-smoke`, so the prior consume is preserved.

Production launch keeps the T010-R1 detached context: app creation, monitor registration, app-ID acknowledgment, and `Function.spawn` occur while `app.run(detach=True)` remains open.

The six predetermined discovery narratives, locked numerical policy, 48-vector / 8-iteration geometry, checksums, and independent reproduction criteria are unchanged. Full extraction remains disabled.

The authorized launch consumed `T010-R2-pretrained-extraction-smoke` and then failed because the models volume already contained the verified NRC lexicon from the original T010 attempt. No R2 app ID was created and no pretrained activation vectors were extracted. Evidence is in `execution_records/t010_r2/`.
