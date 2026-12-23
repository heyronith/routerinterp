# IPR-03 calibration-campaign production path

Baseline: `699e3135b85b96a6a20253a0d9a99b0819e1da65`.

Paid execution remains disabled. The 48-prompt prospective evaluation
is locked. T013 was not started. Original negative results and
scientific thresholds are preserved.

## Scope

This package prepares pretrained routing-Jacobian construction,
numerical-policy comparison and magnitude calibration under each
eligible numerical policy. It does not authorize or execute the
prospective positive-control evaluation. Offline dose rows are a
fidelity diagnostic on the frozen expert-targeted direction.
Jacobian-direction doses remain pending authorized pretrained
construction.

## Partitions

Topic independence uses canonical research topic groups (sha256(topic_or_scenario_family)).
Construction prompts: 64 (60 canonical topic groups).
Calibration prompts: 16 (14 canonical topic groups).
Locked evaluation prompts: 48 (48 canonical topic groups).

## Joint three-dose power

Topic-clustered per-dose power: 0.887.
Joint power if doses are independent: 0.699.
Joint power if doses are perfectly correlated: 0.887.

## Proposed calibration expenditure

Projected GPU cost $1.3712; timeout reservation $2.7838 (modal_function_timeout_plus_startup_and_scaledown); proposed ceiling $3.00.

Stop for scientific review and owner authorization.
