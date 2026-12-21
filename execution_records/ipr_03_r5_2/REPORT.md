# IPR-03-R5.2 — Routing Audit Execution

- Baseline: `c1bd80a4818fc43f7e07901d2dc5727d8e21a751`
- Execution SHA: `5657deaff0bc1e26c96b88add14b0186bf3b6266`
- Authorization CI: https://github.com/heyronith/routerinterp/actions/runs/50814117965, success at the execution SHA before launch
- Invocation and campaign: `IPR-03-R5_2-routing-trace-audit`
- Modal app ID: `ap-RV1yTqK9sLdUn64smisyPo`
- Function call ID: `fc-01MACGS5FKRNMYFPP4W32VN1ZK`
- Owner-authorized ceiling: **$0.63**
- Stable measured expenditure: **$0.01128062**
- Modal routing-audit worker: **failed**
- Launches: **1**
- Routing-audit authorization after execution: **disabled**
- IPR-03 gate: **NOT CLEARED**

## Execution

Audit-only authorization was committed and pushed at `5657deaff0bc1e26c96b88add14b0186bf3b6266`. CI succeeded at that SHA before launch. The authorization allowed only invocation `IPR-03-R5_2-routing-trace-audit`. CPU production, GPU engineering, hardware benchmarks, calibration and re-extraction remained unauthorized.

The invocation identity uses an underscore in `R5_2` because campaign and invocation identities reject periods.

One detached Modal audit was launched with 8 CPU cores, 32 GiB memory, a 1,800-second worker timeout, one container and zero automatic retries. The app ID was persisted in `app_identity.json` before spawn. The function call ID was persisted in `launch_identity.json` immediately after spawn.

The local launcher process exited shortly after launch and wrote no standard output or standard error. Its lifecycle did not record monitoring, termination, billing or retrieval. The detached app remained running. The first recovery process also exited after writing only `recovery/20261221T144132848344Z/recovery_identity.json`. A foreground recovery then reconnected to the persisted app ID and function call ID. Recovery did not call spawn, and no duplicate worker was launched. The Modal app list after execution contains only `ap-RV1yTqK9sLdUn64smisyPo` for this audit.

The worker failed with:

```text
PreflightError: cannot list committed discovery evidence: [Errno 2] No such file or directory: 'git'
```

The failure occurred in `load_committed_discovery_evidence`, which runs `git ls-files` to confirm that discovery evidence is committed. The Modal CPU image used by the audit does not contain the `git` executable. The function call status is `FAILURE`. The app log is archived in `execution_records/ipr_03_r5_2/launch_logs/app_logs.txt`.

The local preflight in `execution_records/ipr_03_r5_2/acceptance/routing_audit_local_preflight/` ran on a machine with Git and completed successfully. It did not expose the missing remote Git executable.

## Acceptance criteria

| Criterion | Result |
| --- | --- |
| 1. Verify all 120 expected routing traces | **Not met by the Modal worker.** The worker failed before producing `routing_trace_audit.json`. |
| 2. Compare retrospective hashes against the frozen local audit | **Not met by the Modal worker.** No remote audit records were produced. |
| 3. Independently reproduce expert 4 selection, class support, evaluation prompts and direction | **Not met by the Modal worker.** No remote selection output was produced. |
| 4. Report missing records, category coverage and integrity limitations | Reported below from the supplementary local check and the frozen local audit. |
| 5. Verify termination, artifact seals and run identity | Termination verified. Run identity includes the execution SHA. **Artifact seal is missing** because the worker failed before sealing. |
| 6. Recheck billing settlement, reconcile both ledgers and release reservations | Met. |

## Supplementary local check

After the failed run, the volume directory `t012/T012-B-routing-extraction-pilot` was downloaded read-only. The audit and expert-selection functions were run locally on that download. This result is stored in `execution_records/ipr_03_r5_2/supplementary_local_check/`. It is a local computation and is not output from the Modal worker.

- Manifest records: 120. Routing files present: 120. Verified records: 120.
- All 120 retrospective routing hashes match `execution_records/ipr_03_r5/routing_trace_local_audit.json`.
- Selected expert: 4.
- Class support: 60 routed and 60 unrouted records, with 15 topics in each group.
- Evaluation prompts: 8, matching the frozen evaluation record IDs and token-sequence hashes.
- Direction SHA-256: `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b`.
- Selection SHA-256: `1ed52f5c22136d9635b2ba2b9dcc2b9e904d8c04b7b14208dfe1b0d02d6234ff`.
- Every compared selection field matches `execution_records/ipr_03_r5_1/engineering_expert_selection.json`.
- Category counts: calmness 30, desperation 30, frustration 30, relaxation 30.
- Missing natural categories: anxiety and fear.
- Natural-category records without routing traces: 600.

The frozen artifacts remain unchanged:

- `execution_records/ipr_03_r5/routing_trace_local_audit.json`: SHA-256 `4c37192a4c2397363e29258fda4b8bb24e4f312b71b3feb2d1eb671741c20316`
- `execution_records/ipr_03_r5_1/engineering_expert_selection.json`: SHA-256 `1ec48d7d197bde2180c333421f8c1dee60c61e821d7e475e5f52f7428a6f6e7b`

## Integrity limitations

The routing-file hashes are retrospective audit hashes computed after extraction. They are not original extraction-time seals. None of the 120 records has an original extraction-time routing seal. The committed manifest lists activation and text hashes and no per-trace routing hashes.

`execution_records/ipr_03_r5_2/existing_trace_integrity.json` compares all 243 files in the post-run volume download with the copy downloaded during preparation. All 243 file hashes match. The worker itself did not write its before-and-after trace hash record because it failed earlier.

## Termination, seals and identity

Recovery stopped app `ap-RV1yTqK9sLdUn64smisyPo` and verified state `STOPPED` at 2026-12-21 14:42:15 UTC. The stop evidence app ID matches the launched app ID.

Retrieved output from `ipr03_r5_1/routing_trace_audit/IPR-03-R5_2-routing-trace-audit` contains only:

- `campaign_identity.json`
- `invocations/IPR-03-R5_2-routing-trace-audit.json`

Both record campaign and invocation `IPR-03-R5_2-routing-trace-audit` and execution SHA `5657deaff0bc1e26c96b88add14b0186bf3b6266`. There is no `artifact_seal.json`, and artifact verification failed with `retrieved output lacks worker-generated artifact_seal.json`.

## Billing and ledgers

| Observation (UTC) | Measured cost |
| --- | ---: |
| Recovery initial observation, 14:42:18, provisional | $0.00563900 |
| Recheck 1, 14:43:13 | $0.00845853 |
| Recheck 2, 14:44:14 | $0.01128062 |
| Recheck 3, 14:45:15 | $0.01128062 |
| Recheck 4, 14:46:25 | $0.01128062 |

The stable cost is $0.01128062: CPU $0.00672854 and memory $0.00455208.

The project ledger records $0.01128062 for `IPR-03-R5_2-routing-trace-audit`. Its $0.63 reservation is released, outstanding reservations are $0, and the consumed total is $29.61486997.

The stage ledger records the invocation as settled at $0.01128062. `settle_invocation` left the stage `committed_usd` at the reserved $0.63, so that field was recomputed from the settled amount to $0.01128062. Snapshots are in `execution_records/ipr_03_r5_2/ledger/`.

## Authorization

After execution, `ROUTING_AUDIT_AUTHORIZED` and `ROUTING_AUDIT_PAID_EXECUTION_AUTHORIZED` were set to false. The post-execution state is recorded in `execution_records/ipr_03_r5_2/authorization_disabled.json`. The authorization record used at launch is preserved in `execution_records/ipr_03_r5_2/authorization.json`.

## Evidence paths

- `execution_records/ipr_03_r5_2/lifecycle/routing_trace_audit/IPR-03-R5_2-routing-trace-audit/IPR-03-R5_2-routing-trace-audit/`
- `execution_records/ipr_03_r5_2/lifecycle/routing_trace_audit/IPR-03-R5_2-routing-trace-audit/IPR-03-R5_2-routing-trace-audit/recovery/20261221T144155806805Z/`
- `execution_records/ipr_03_r5_2/launch_logs/`
- `execution_records/ipr_03_r5_2/supplementary_local_check/`
- `execution_records/ipr_03_r5_2/existing_trace_integrity.json`
- `execution_records/ipr_03_r5_2/ledger/`
- `execution_records/ipr_03_r5_1/stage_budgets/routing_trace_audit.json`

## Unresolved findings

- The Modal routing-trace audit failed because the remote image lacks `git`, which committed discovery evidence loading requires. Acceptance criteria 1–3 are unmet by the Modal execution, and the remote output has no artifact seal.
- The local launcher exited before completing lifecycle monitoring. Recovery reconnected using the persisted identities, but the original launcher lifecycle records for monitoring, termination and billing are absent.
- `settle_invocation` does not recompute the stage ledger's `committed_usd` after settlement.
- The routing hashes remain retrospective and are not original extraction-time seals.
- Anxiety and fear have no routing traces, and 600 natural-category records lack routing traces.
- Production-statistics calibration has not run.
- No re-extraction, calibration, GPU engineering, CPU production, T013 or sealed-test access was performed.
- The R5.1 ledger test expected the consumed total to remain $29.60358935. After the audit charge was recorded, that assertion failed locally. The test now accepts the earlier total plus the recorded audit charge, limited to the $0.63 ceiling. The failed run is preserved in `execution_records/ipr_03_r5_2/acceptance/pytest_after_execution_ledger_assertion_failure.txt`. The subsequent local suite passed: 1,092 passed and 3 skipped.
- IPR-03 remains uncleared.
