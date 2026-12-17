# T010-R6 pretrained smoke execution

**Status:** attempted. Scientific acceptance criteria were not met.  
**Baseline:** `810f01fe1b4ac332b5af258b8f79a5fed94638ba`  
**Execution commit:** `de4f1d77f3997ec71f07f85b769f7c876e80dd46`  
**Cumulative planning budget:** `$4`.

T010-R6 registered `T010-R6-pretrained-extraction-smoke` without resetting historical original, T010-R2, or T010-R4 ledger consumes. The execution entry used that run ID, the R5 provenance-corrected extraction path, and attempt-specific monitor, volume, and evidence directories.

Fixture artifact retrieval was verified before GPU submission. One pretrained smoke run was executed. App `ap-kyhW5hqIvsQQmbOKYSwY43` started the L40S orchestrator and reached extraction after checkpoint provenance verification, then failed because remote `QCEngine` could not open `/configs/dataset_qc.toml`. No activation vectors were written. The app was stopped and verified. Ledger consume is `$3.2222704`. Immediate platform billing was unavailable. A later billing recheck reports R6 platform billing `$0.02273997`.

Historical T010 through T010-R5 evidence remains unchanged. Evidence: `execution_records/t010_r6/`. Stop for independent audit.
