# IPR-03 relative-dose successor closeout

Scientific baseline: `ff5d166fa625a998c2ef22060fac556997e99410`.
Execution commit: `bcb0d3999b36a8d6dc7a5e498322db50e5b21aa1`.

## Outcome

**FAIL — integrity_failure.** One authorized campaign was launched. The numerical-preflight GPU worker aborted before condition-A capture because the remote image did not include the 16 archived calibration carried-state chunks required to authenticate the locked median norm `88.1645599993365`.

The registered 4,752-perturbation numerical preflight was not executed. Intervention packs were not executed. The 12 evaluation invocations were not started. This is not a measured P2-F2 numerical failure, so the numerical-FAIL terminal that would terminate the Huginn representation-intervention pathway was not applied.

The registered integrity mapping stops for architecture replacement versus termination adjudication. Automatic relaunch is refused. Doses, prompts, and the frozen direction were not changed.

## Independent reproduction

Locally, the calibration archive contains 16 carried-state chunks and authenticates median `88.1645599993365`. The packaged Modal inputs omit `execution_records/ipr_03_calibration/production/archived_checkpoints`. Replaying the missing-archive condition reproduces: `calibration carried-state archive has 0 chunks, expected 16`.

## Expenditure

Measured unique Modal billing after settlement rechecks: `$0.046992`. Reservation `$2.7837636`. Campaign ceiling `$16`. GPU app `ap-HsxYHWjQ0PyXe8BukAjZw2` is STOPPED.

## Locks

Paid execution is disabled. Sealed-test data were not accessed. T013 was not started. IPR-03 is not cleared. Stop for independent scientific audit.
