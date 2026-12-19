# T011-R2-D-R2 — Remote Execution Integration

- Baseline: `31b8ea31426ec67b8e6b077cf4976555d1625b39`
- Archive SHA (may be dirty at write time): `31b8ea31426ec67b8e6b077cf4976555d1625b39` (dirty)
- `CPU_ANALYSIS_AUTHORIZED`: False
- `GPU_EXECUTION_AUTHORIZED`: False
- Envelope: $2.50
- Paid Modal / genuine analysis: **not executed** ($0)

## Blockers resolved

1. Historical T010 activations + dependencies packaged into the Modal CPU image;
   Path-C inputs bound to explicit remote volume paths under
   `/models/t011_r2/ap-LsK2EjM5lqXNLPb3Jz3zK1/…`.
2. Remote provenance uses the launcher's verified clean git SHA
   (`analysis_implementation_sha` in payload); workers refuse fabricated/local SHA lookup.
3. CPU worker authorization verifies the code flag + token, then propagates
   `T011_R2_CPU_ANALYSIS_EXECUTE` (no chicken-egg). Modal function injects the env.
4. Full workflow: reserve $2.50 → detached launch → function-call poll → continuous
   watchdog → verified termination (completion + matching app_id) → output retrieve →
   billing reconciliation.

## Verification ($0)

- Synthetic path + packaging: `authorization_gate.json`
- Authorized branch in isolated remote-equivalent FS with mocked Modal:
  `authorized_branch_isolated.json`

## Stop

Research-lead verification required before `CPU_ANALYSIS_AUTHORIZED=True` and paid
execution. No T012.
