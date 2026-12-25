# R003-R1 — Point-by-point IPR-R1 response

The original report remains unchanged in `reviews/IPR-R1.md`. The
REMEDIATE verdict is preserved. This note records the implementation
response. It does not clear IPR-R1.

## F1

R003 FENR/TALV aliasing is preserved as a rejected-dataset finding.
Battery A and D capture stimuli no longer carry arbitrary response
labels. Where labels are necessary, A/D capability and functional
mappings are counterbalanced. The corrected audit fails the rejected
R003 dataset.

## F2

The danger-versus-routine pair is replaced. Battery A crosses fear/calm
with hazard present/absent and matches objective circumstances within
contrasts. Battery D is the separate impersonal danger battery.

## F3

`H_constraint` remains the Battery C model. Affect is discovered on
Battery A only. Constraint labels are not affect labels.

## F4

Rank-1 paired mean-difference directions, cross-fit L2 readouts,
orientation, donor rules, site, positive-control contrast, TVD floor
and fidelity floor are frozen in `protocol.json`.

## F5

Capture remains prefix-only. Behavioral causal measurements intervene
at the interior prefix-end token of the full-prompt forward that
produces the scored response. Separate unperturbed behavioral forwards
are forbidden. Sequence-length-dependent initialization is recorded.

## F6

The original affective question is treated as identifiable only if A, D
and C remain separable. The redesigned contrasts specify that
separation at design stage. Empirical failure remains possible. If
later measurement shows collapse onto danger or constraint evaluation,
stop affect claims.

## F7

The executable audit now fails label-order aliasing, danger/affect
confounds, missing A/D/C batteries and constraint-based affect
discovery. The rejected R003 dataset fails that audit. The new dataset
passes.

## STOP decision

Design-stage identifiability is adequate for the redesigned batteries.
R003-R1 does not issue a STOP recommendation. IPR-R1 remains uncleared
pending research-lead audit and independent verification.
