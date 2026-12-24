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

Confirmatory T013, sealed-test access and IPR-03 clearance remain locked. No automatic relaunch after failure.
