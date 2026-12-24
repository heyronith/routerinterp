# IPR-03 relative-dose successor experiment

Baseline: `cc0a880148f1063a5c9720e5c832c31d1afbaeb8`.
Campaign: `IPR-03-relative`.

This package separately preregisters a relative-dose BF16 engineering
experiment. The original prospective result remains FAIL numerical
and is never pooled with this successor.
Paid execution remains disabled. T013 was not started. The sealed
test was not accessed.

## Relative doses

Authenticated calibration median norm: `88.1645599993365`.
Relative doses retain full numerical precision:
`[0.0068054556162307775, 0.012760229280432708, 0.022684852054102592]`.
Rounded percentages from the numerical-failure review are not
registered.
Original absolute doses used in the derivation: `[0.6, 1.125, 2.0]`.
Median authentication matched: True.

## Frozen methodology preserved

Direction SHA-256: `4dad340cecfea858075426929631bd87d7b31cea35e6c0d21a5067f44ba8fe1e`.
BF16 FlashAttention policy retained.
32 isotropic controls, realized-norm matching,
A-D contrasts, statistical gates and both 0.95 fidelity thresholds
are preserved.

## Evaluation prompts and exposure

All 48 evaluation prompts are retained.
The 48 evaluation prompts retain prior exposure to their condition-A numerical states from the original prospective preflight. That exposure is distinct from routing-outcome exposure. No P2-F1 or A-D routing quantities were observed.
Prior numerical-state exposure is distinct from routing-outcome
exposure. Diagnostic relative-dose fidelity on retired evaluation
states is not a successor gate.

## Natural-range relationship

Historical natural-range cap: `2.8189614013038113`.
The historical rule applied that cap to whole strength levels.
Relative dosing makes the absolute L2 dose prompt-dependent.
No clipping or silent relaxation is applied.
Calibration design-basis maxima: rho 0.0068054556162307775: 0.9258770414226656, rho 0.012760229280432708: 1.736019452667498, rho 0.022684852054102592: 3.0862568047422188.
Calibration states above the natural-range cap: rho 0.0068054556162307775: 0, rho 0.012760229280432708: 0, rho 0.022684852054102592: 1.
Retired evaluation-state diagnostic maxima: rho 0.0068054556162307775: 1.023911792811136, rho 0.012760229280432708: 1.9198346115208802, rho 0.022684852054102592: 3.4130393093704536.
Any revised range constraint requires explicit external approval.
Launch remains blocked until that approval and independent
pre-launch review are recorded.

## Preflight and carried-state consistency

Authenticated numerical preflight must complete on all 48 prompts
before intervention execution. Evaluation carried-state hashes must
match the authenticated preflight hashes.

## Terminal decision rule

Numerical FAIL terminates the Huginn representation-intervention
pathway. Scientific FAIL adjudicates architecture replacement versus
termination. INCONCLUSIVE is reported without rerunning. PASS is
independently audited against IPR-03 clearance requirements.
One prospective attempt only.

## Proposed expenditure

Projected GPU cost $11.8271.
Sequential peak outstanding cost: $13.6305.
Proposed cumulative campaign ceiling: $16.00.
The original prospective spend of $0.05078277 is historical and is
not pooled into this successor ceiling.
Revised expenditure verification remains required.

Stop for independent pre-launch review.
