# T010-R4 pretrained smoke execution

**Status:** attempted. Scientific acceptance criteria were not met.  
**Baseline:** `526e20848e1d935da33d30d19393807f3215a33b`  
**Execution commit:** `02021530a2d07866dfad3dd11725ff0ab4827771`  
**Cumulative planning budget:** `$3`.

T010-R4 registered `T010-R4-pretrained-extraction-smoke` without resetting the original T010 or T010-R2 ledger consumes. The execution entry point used that run ID and attempt-specific monitor, volume, and evidence directories.

Fixture artifact retrieval was verified before GPU submission after a destination-directory correction. One pretrained smoke run was executed. App `ap-dnes2C9ezErxedm2YnXudz` started the L40S orchestrator, loaded the pretrained model, applied locked Path C, and failed because load metadata lacked `checkpoint_id`. No activation vectors were written. The app was stopped and verified. Ledger consume is `$2.4167028`. Platform billing remains unavailable and is not treated as `$0`.

Historical T010, T010-R1, T010-R2, and T010-R3 evidence remains unchanged. Evidence: `execution_records/t010_r4/`. Stop for independent audit.
