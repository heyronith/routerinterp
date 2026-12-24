# IPR-03 prospective evaluation closeout

Scientific baseline: `9e8b4d8d12b7888e78c93e3fe4b26e4e1bbf9ae1`.

## Outcome

**FAIL — numerical_failure.** Numerical preflight ran on all 48 locked evaluation prompts and all 4,752 production BF16 perturbations. Thirty isotropic-control P2-F2 cosine checks failed on the first prompt at dose 0.6. Intervention packs were not executed. The 12 evaluation invocations were not started.

This early stop is classified under the registered taxonomy as FAIL numerical (R3). Automatic relaunch is refused. Doses, prompts, and the frozen direction were not changed.

## Recovery

The local supervisor process died after launch while the detached Modal app continued. Recovery stopped the app, retrieved artifacts, and settled billing. This was not a scientific rerun.

## R1 re-aggregation

Evaluation chunks do not exist because evaluation never started. Archived preflight states were recomputed with `preflight.py` at `9e8b4d8`. Failures match the archive. `aggregate.py` refuses an empty chunk list.

## R2 erratum

Power-labeling erratum is recorded in `power_labeling_erratum.json`. Hashed methodology artifacts were not modified.

## Expenditure

Measured unique Modal billing: `$0.05078277`. Reservation `$2.7837636`. Campaign ceiling `$16`. GPU app `ap-iFSG9tmdWJsKVw7r9qf6cU` is STOPPED.

## Locks

Paid execution is disabled. Sealed-test data were not accessed. T013 was not started. IPR-03 is not cleared. Stop for independent scientific audit.
