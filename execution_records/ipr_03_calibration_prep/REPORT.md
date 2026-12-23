# IPR-03 calibration-campaign production path

Baseline: `c6ad392935922c5a7a9b887ab19ac79d8e7ed024`.

Paid execution remains disabled. The 48-prompt prospective evaluation
is locked. T013 was not started. Original negative results and
scientific thresholds are preserved.

## Scope

This package prepares pretrained routing-Jacobian construction,
numerical-policy comparison and magnitude calibration. It does not
authorize or execute the prospective positive-control evaluation.
Offline dose rows are a fidelity diagnostic on the frozen
expert-targeted direction. Jacobian-direction doses remain pending
authorized pretrained construction.

## Partitions

Construction prompts: 64 (60 topics).
Calibration prompts: 16 (14 topics).
Locked evaluation prompts: 48 (48 topics).

## Joint three-dose power

Topic-clustered per-dose power: 0.887.
Joint power if doses are independent: 0.699.
Joint power if doses are perfectly correlated: 0.887.

## Proposed calibration expenditure

Projected GPU cost $0.8937; timeout reservation $1.7873; proposed ceiling $2.00.

Stop for scientific review and owner authorization.
