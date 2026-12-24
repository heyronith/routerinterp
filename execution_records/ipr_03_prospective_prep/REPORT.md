# IPR-03 prospective external-review conditions closeout

Baseline: `4682f3505a49cf6d326a5122693c9a33d2f67710`.

Independent reviewer verdict: APPROVED WITH CONDITIONS.
The mandatory conditions are implemented in this package.
Paid execution remains disabled. T013 was not started. The sealed
test was not accessed. Original negative results are preserved.

## Frozen inputs

Direction SHA-256: `4dad340cecfea858075426929631bd87d7b31cea35e6c0d21a5067f44ba8fe1e`.
Doses: `[0.6, 1.125, 2.0]`.
Isotropic controls: 32.
Fidelity thresholds remain 0.95 / 0.95.
Evaluation prompts: 48.
BF16 is retained to preserve the original model's computational
policy.

## Dominance gate

The requirement that at least half of prompts exhibit nonzero B-C
is removed. At every dose the paired Student-t 95% lower confidence
bound must remain positive after excluding any single evaluation
prompt, and at least 6 distinct prompts must
exhibit both positive treatment B-C and positive
treatment-minus-mean-control paired differences.

## Power and outcome interpretation

Power is reported as dose-specific scenario analyses, including
plausible low-dose routing-flip frequencies, cross-dose dependence
and every proposed statistical success gate.
Historical old-direction measurements:
`execution_records/ipr_03_positive_control_precision/prompt_dominance.json`.
Those measurements used the historical expert-targeted direction.
They are distinct from assumptions about the frozen Jacobian
direction.
PASS requires every numerical, integrity, superiority and dominance
gate. INCONCLUSIVE is reserved for technically valid results with
positive but insufficiently supported effects. FAIL covers unmet
numerical, integrity or directional-effect requirements, with
numerical failure distinguished from scientific failure.
No post-unblinding reruns, dose changes, prompt substitutions or
direction optimization are permitted.
Low-dose all-success-gate scenario power at 6 of 48 flips: 0.092.
Low-dose all-success-gate scenario power at 24 of 48 flips: 0.958.
Several sparse low-dose Jacobian-direction scenarios remain below
the 0.80 target. Those figures are scenario assumptions, not
measurements of the frozen direction.

## Numerical preflight

Before any B-D intervention packs, condition A is executed for all
48 locked evaluation prompts. Using the authentic carried states,
all 4752 planned treatment and control
perturbations are evaluated with production BF16 arithmetic and
realized-norm matching, including actual matched control scales.
State hashes, requested and realized perturbations, fidelity
measurements and control-matching errors are archived. If any
registered numerical requirement fails, the campaign stops before
intervention execution. Doses and prompts are not changed.

## Prompt-level and topic-level independence

Prompt-level independence is preserved. The 48 evaluation prompts
are disjoint from construction, calibration and the failed-campaign
prompts.
Topic-level independence from construction is not available. All 48 evaluation topics were represented during direction construction.

## Measurement interpretation

Gradient verification is directional-derivative consistency rather
than complete Jacobian verification.
At the measured routing sites, B-C equals B-A whenever C matches A.
Conditions C and D are integrity checks. They are not independent
evidence of representation-routing interaction.
Statistical inference is conditional on the fixed shared isotropic
control ensemble.

## Proposed expenditure

Projected GPU cost $11.8271.
The numerical preflight is included in this total and remains within
one invocation reservation.
Invocations run sequentially. Each invocation reserves one Modal
timeout amount of $2.7838.
Sequential peak outstanding cost: $13.6305.
Proposed cumulative campaign ceiling: $16.00.
Baseline-forward caching is not introduced.

Stop for independent scientific review.
