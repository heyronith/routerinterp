# T012-D-R2 local monitor failure

After the Modal calibration function hit its **7200s** timeout, `FunctionTimeoutError`
propagated out of `monitor_until_termination` / `poll_function_call`. The local
orchestrator exited without writing `calibration_monitor.json` or
`execution_result.json`.

## Recovery (post-hoc, $0)

- Archived failure under `t012_d/r2_closeout/calibration_failure/`
- Measured billing `$1.051341` for `ap-nfm6nSfjAauF58PikV2bdl`
- Verified app termination `STOPPED`
- No automatic retry; no methodology redesign

Machine-readable: `monitor_failure.json`.
