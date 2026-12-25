# T017-R1 — Final reporting scope for H3 bounds and readout attenuation

**Task:** FINAL research campaign closure  
**Baseline:** `24bb94d4aadf017c55f4f0658a3ffc5a8ef85311`  
**Additional expenditure:** `$0.00`  
**Original T017 synthesis and go/no-go:** preserved unchanged  
**R002 T017-R1 documentary corrections:** preserved  
**IPR-04:** FAIL — REMEDIATION REQUIRED  

This addendum completes outstanding T017-R1 reporting. It does not rewrite
`docs/T017_SCIENTIFIC_SYNTHESIS.md`, `docs/T017_GO_NO_GO_DECISION.md`, or
the R002 correction files. Quantities below were recomputed from archived
measurements and match `reviews/ipr_04_evidence/ipr04_reanalysis_output.json`
within `1e-6` (observed max abs diff `1.78e-15`).

## 1. Scope of the H3 effect bound

The registered H3 odd estimator is `0.013369279276482538` logits, with
topic-level 95% interval `[-0.03158279, 0.05832135]`. Converted with the
discovery iteration-2 in-sample readout SD `3.8849996067038477`, that is
`0.00344126` SD, SD interval `[-0.00812942, 0.01501193]`.

**This bound is absolute.** It is an exploratory upper limit on
routing-mediated readout change, in natural readout SD, under the tested
single-shot dose, site, window, sample and controls. Absolute
routing-mediated readout effects above about `0.015` SD are excluded
exploratorily under those tested conditions.

**This bound is not a relative-feedback bound.** The treatment's own
iteration-2 odd total effect is `0.02642571` in-sample SD. The H3 upper
limit is about `0.57` of that persisting signal (`0.01501193 / 0.02642571
= 0.568`). The registered H2/H3 tests are therefore uninformative about
relative feedback versus the persisting approximately `0.03` SD signal.
They cannot exclude feedback that is a substantial fraction of the
remaining readout trace.

The registered H3 classification remains inconclusive. The data do not
demonstrate reinforcement, suppression, a practical zero, or absence of
routing feedback.

The H3 SD interval lies entirely inside the protocol's provisional
`0.1–0.2` SD equivalence bounds. Those bounds remain provisional. Lying
inside them does not establish practical equivalence for relative
feedback, and it does not convert the registered inconclusive
classification into a demonstrated null.

The R002 T017-R1 sentence that the registered H3 interval is "tight
relative to the persisting signal" is withdrawn for terminal
interpretation. The interval is tight in absolute SD units. Relative to
the persisting signal it is not tight.

## 2. Interpretation of readout attenuation

The reviewer estimated that the same 1-SD intervention shifts the
iteration-0 readout by about `1.23` SD, so about 2% of the readout effect
persists to iteration 2 (`0.02642571 / 1.23 ≈ 0.0215`). That injection-site
figure remains a reviewer estimate. Post-intervention iteration-0
validation states are not in the archived 24-prompt raw measurements.
Independently computed discovery iteration-0 in-sample SD is
`4.830354316674911`. Independently computed quantities from the archive
are the discovery SDs and the iteration-2 effects.

Attenuation is the strongest competing explanation for the H2/H3 nulls.
It explains why those tests tightly bound absolute feedback while
remaining uninformative about relative feedback. It does not show that
affect representations are absent, and it does not show that routing
feedback is absent. A later measurement of persistence would still be
needed before any stronger attenuation claim could be made. No such
measurement is authorized.

## 3. Claim limits retained

Claims remain limited to: no evidence of affect-specific routing
modulation or routing-mediated feedback under the tested single-shot
conditions, with bounded absolute effects. The record must not claim
absence of affective feedback or absence of affect representations.
Scaling and confirmation are not justified.
