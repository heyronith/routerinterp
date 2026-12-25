# IPR-04 F1–F4 closure verification

**Task:** FINAL  
**Reviewed baseline:** `24bb94d4aadf017c55f4f0658a3ffc5a8ef85311`  
**Mode:** `$0`, CPU recomputation from archived measurements  
**Original IPR-04 report:** `reviews/IPR-04.md` Section A, unchanged  
**Original verdict:** FAIL — REMEDIATION REQUIRED  

This record is closure verification of the outstanding documentary
corrections. It is not a new external phase review, and it does not
rewrite the original reviewer text.

## Method

Quantities were recomputed with
`routerinterp.representations.r002.t017_r1.compute_t017_r1_corrections`
from the archived 24-prompt recovery measurements, T010 discovery
states, T011 probes and the pinned natural-contrast pattern. The
recomputed set matches
`reviews/ipr_04_evidence/ipr04_reanalysis_output.json` within `1e-6`
(observed max abs diff `1.7763568394002505e-15`).

Documentary acceptance criteria from IPR-04 F1–F4 were then checked
against `docs/T017_R1_SYNTHESIS_CORRECTIONS.md`,
`docs/T017_R1_GO_NO_GO_CORRECTIONS.md` and the FINAL scope addendum
`docs/T017_R1_FINAL_REPORTING_SCOPE.md`.

## Findings

| Finding | Acceptance criterion | Verified? | Evidence |
| --- | --- | --- | --- |
| IPR-04-F1 | Report B−A, C−A, D−A and the odd total effect in natural readout SD, with out-of-fold SD; match re-analysis within `1e-6`; state the bound and the attenuation caveat | Yes, with FINAL scope addendum | In-sample SD `3.8849996067038477`; out-of-fold SD `4.236951310198275`; H3 SD CI `[-0.00812942, 0.01501193]`; absolute bound about `0.015` SD; relative-feedback tests uninformative |
| IPR-04-F2 | Report treatment odd cosine, family odd/\|odd\|/even cosines and treatment rank; stop citing arbitrary-sign families as specificity evidence | Yes | Treatment odd cosine `-0.02043214`; absolute odd rank 25; R002 text restricts sign-sensitive comparison |
| IPR-04-F3 | Report crossed intervals; correct family claims | Yes | Isotropic and lexical-relaxation natural-cosine crossed intervals include zero; only lexical desperation remains below zero |
| IPR-04-F4 | State positive-control history; lexical result is retrospective; claims must not assert absence of affective feedback | Yes | R002 correction and terminal report retain that limitation |

The R002 T017-R1 sentence that the H3 interval is "tight relative to the
persisting signal" did not meet the required bound-scope distinction.
FINAL completed that reporting: the bound is absolute; the tests remain
uninformative about relative feedback; the registered H3 classification
remains inconclusive.

The approximately 2% persistence ratio remains a reviewer estimate,
because post-intervention iteration-0 validation states are not in the
archived 24-prompt raw measurements.

## Status

F1–F4 documentary corrections are verified by this archived
recomputation. IPR-04 remains **FAIL — REMEDIATION REQUIRED** and
**NOT CLEARED** pending research-lead evaluation of this verification
and the FINAL closure. This record does not clear the gate.

Claims must not assert absence of affective feedback or absence of
affect representations.
