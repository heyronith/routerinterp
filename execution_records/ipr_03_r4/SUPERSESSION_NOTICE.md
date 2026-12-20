# Supersession notice — IPR-03-R3 / R2 production-readiness claims

**Date:** 2026-12-19  
**Superseding task:** IPR-03-R4  
**Baseline:** `8dae1f2b3525bbd1c1075bff7887077100d70901`

## What is superseded

The following readiness claims are **incorrect** and must not be cited as evidence that B1–B9 were production-complete:

- `execution_records/ipr_03_r3/REPORT.md` — “B1–B9 resolved in executable production code paths”
- `execution_records/ipr_03_r3/FINDING_MATRIX.md` / `.json` — blocker `Resolved (code) = True` without Path-C forwards, hook-derived masses, genuine lifecycle, or feasible runtime
- `ROADMAP.md` (pre-R4) status line claiming IPR-03-R3 production contract complete for B1–B9
- `tests/test_ipr03_r3_acceptance.py` as a production gate (weakened relative to the independent audit suite)

## What is preserved

Historical evidence under `execution_records/ipr_03_r1/`, `ipr_03_r2/`, `ipr_03_r3/` is **retained** (not deleted), including the independent engineering audit archive and original readiness tests.

## Replacement

- Production paths: `ipr03_r4` + `modal_jobs/ipr03_r4_*.py` (T008/T010/T011 reuse)
- Acceptance gate: `tests/test_ipr03_r4_acceptance.py`
- R2/R3 Modal launchers: retired (raise `PreflightError`)
