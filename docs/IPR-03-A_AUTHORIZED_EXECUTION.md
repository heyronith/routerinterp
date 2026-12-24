# T013–T016 — Authorized exploratory scientific execution

**Baseline:** `f06493a86af0b6dd4cc1340383177dc3fd40f6b6`  
**Ceiling:** `$5` cumulative, including outstanding reservations.  
**Timeout:** 1,800 s. Six sequential invocations.

The supervisor loads authenticated validation texts locally, launches the production Modal backend, and retrieves artifacts from `ipr03_a/outputs/{invocation_id}`. Paid execution still requires `IPR03_R4_PAID_EXECUTE=1` and `IPR03_A_PAID_EXECUTE=1`, a clean committed tree, and green CI at the execution SHA.

```
IPR03_R4_PAID_EXECUTE=1 IPR03_A_PAID_EXECUTE=1 \
PYTHONPATH=src:. python -m routerinterp.representations.ipr03_a.supervise
```

Confirmatory T013, sealed-test access and IPR-03 clearance remain locked.

## Execution outcome

Execution at `79910f6c04d3a8325ec1c3788d51e3ff485f5101` failed in invocation `IPR-03-A-exploratory-pilot-gpu_0000` before scientific forwards. The remote worker could not read `artifact_seal.json`. Measured spend `$0.051539`. GPU termination verified. No automatic relaunch. Closeout: `execution_records/ipr_03_a/production/CLOSEOUT.md`.
