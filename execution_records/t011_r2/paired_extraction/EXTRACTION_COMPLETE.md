# T011-R2-B — Controlled extraction complete (analyze blocked)

## Dual budget gates (pre-launch)
- T011-R2 $15: pass (unique billing $0 + reservation/envelope)
- Project $30 current: pass (unique T011-family $12.191959 + envelope)
- Evidence: `ACCOUNTING_CORRECTIONS.md`, `budget_reconciliation.json`

## Execution
- Clean SHA: `e0dce79d2adc358718cf2c64917d5ea9e448811c`
- App ID / launch_id: `ap-LsK2EjM5lqXNLPb3Jz3zK1`
- Path: preflight → launch → monitor → retrieve
- `single_use_containers=True` (max_inputs=1 deprecation warning acceptable)
- Both sessions: completed, n_records=120, checkpoint_integrity.ok, observed_runtime.ok
- Distinct container_ids; extractor_kind=path_c_remote; execution_sha matches launch
- Monitor: ok, verified_termination, state STOPPED
- Retrieve: 120 activation files per session, genuine_artifacts=true
- Wall (monitor elapsed): 310.969s ≤ 2110
- Measured unique billing (app): $0.238578 ≤ $3.4455992 (ledger consumed)

## Blocked
- analyze / closeout / T012 / automatic relaunch — per IER-01-R1

## Live A.7
See `live_acceptance_a7.json` (all_ok=True).
