# T013–T016 — Authorized deployment recovery execution

**Baseline:** `224e83a36ce59167b1bdeeac04591a8acad0ff78`  
**Ceiling:** `$5` cumulative, including the original `$0.051539` expenditure.  
**Timeout:** 1,800 s. Six sequential recovery invocations.

Research-lead packaging audit accepted. Execution proceeds under the existing owner authorization and the registered scientific design.

The runtime campaign ledger is copied from the tracked FAIL ledger into the untracked recovery directory so original expenditure is preserved without modifying the tracked execution tree. Monitor resumption uses the persisted execution SHA and never spawns a replacement invocation.

```
IPR03_R4_PAID_EXECUTE=1 IPR03_A_PAID_EXECUTE=1 \
PYTHONPATH=src:. python -m routerinterp.representations.ipr03_a.supervise
```

Recovery identities: `IPR-03-A-exploratory-pilot-recovery-gpu_0000` through `0005`.

## Execution outcome

Execution at `2214704aeedb1d6cf30323e938657baf1cd14c37` completed recovery invocation `IPR-03-A-exploratory-pilot-recovery-gpu_0000` (4 prompts, 616 forwards). The supervisor then refused final billing reconciliation because the first three observations were still rising. GPU termination was verified. Later rechecks settled recovery spend at `$0.71398413`. Cumulative spend `$0.76552313`. Invocations 0001–0005 were not started. No automatic relaunch. Paid execution disabled. Closeout: `execution_records/ipr_03_a/recovery/CLOSEOUT.md`.

Confirmatory T013, sealed-test access and IPR-03 clearance remain locked.
