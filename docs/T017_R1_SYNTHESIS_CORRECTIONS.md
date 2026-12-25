# T017-R1 — Synthesis corrections

**Campaign:** previous exploratory IPR-03-A / T017 pathway  
**Task context:** outstanding IPR-04 documentary remediation, completed under authorized R002 at `$0`  
**Original T017 documents:** preserved unchanged  
**Registered results:** preserved  
**FAIL / no-go:** preserved  
**IPR-04:** FAIL — REMEDIATION REQUIRED; gate not cleared  

This addendum does not rewrite `docs/T017_SCIENTIFIC_SYNTHESIS.md` or
`docs/T017_GO_NO_GO_DECISION.md`. Those files remain the original
registered synthesis. The quantities below are additional reporting
required by the supplied IPR-04 review. They match
`reviews/ipr_04_evidence/ipr04_reanalysis_output.json` within `1e-6`
(observed max abs diff `1.78e-15`).

A separately titled T017-R1 instruction file was not found. Corrections
follow IPR-04 F1–F9 and the R002 authorization.

Reproduce:

```bash
PYTHONPATH=src:. python -m routerinterp.representations.r002
```

Machine-readable record: `execution_records/t017_r1/corrections.json`.

## 1. F1 — attenuation and readout scale

Natural readout SD at iteration 2, discovery, fold-averaged, in-sample:
`3.8849996067038477` logits.

Out-of-fold readout SD at iteration 2: `4.236951310198275` logits.
The out-of-fold SD is not smaller than the in-sample SD on this
archive. Both values are reported.

| Quantity | Logits | Interval | In-sample SD | Out-of-fold SD |
| --- | --- | --- | --- | --- |
| Treatment B−A (+k) | `0.11021854663434394` | `[0.00357439, 0.21686270]` | `0.028370` | `0.026014` |
| Treatment B−A (−k) | `-0.09510922864057338` | `[-0.14550144, -0.04471701]` | `-0.024481` | `-0.022448` |
| Treatment odd total effect | `0.10266388763745866` | `[0.05039403, 0.15493374]` | `0.02642571` | `0.02423060` |
| Treatment − control odd total | `0.11498161698817216` | `[0.05828752, 0.17167571]` | `0.029596` | `0.027138` |
| Secondary C−A (+k) | `0.09566938330677706` | `[0.06406386, 0.12727490]` | `0.02462533` | `0.022580` |
| Registered H2 B−C | `0.01817857493232422` | `[-0.05783566, 0.09419281]` | `0.004679` | `0.004290` |
| Registered H2 D−A | `0.03231726938329409` | `[-0.04390656, 0.10854110]` | `0.008318` | `0.007628` |
| Registered H3 odd | `0.013369279276482538` | `[-0.03158279, 0.05832135]` | `0.00344126` | `0.003155` |
| Registered H3 odd SD interval | | `[-0.00812942, 0.01501193]` SD | | |

The H3 SD interval lies entirely inside the protocol's provisional
0.1–0.2 SD equivalence bounds. Those bounds remain provisional.

Attenuation: the reviewer estimated that the same 1-SD intervention
shifts the iteration-0 readout by about `1.23` SD, so about 2% persists
to iteration 2 (`0.02642571 / 1.23 ≈ 0.0215`). Post-intervention
iteration-0 validation states are not in the archived 24-prompt raw
measurements, so that injection-site figure is retained as a reviewer
estimate. Independently computed discovery iteration-0 in-sample SD is
`4.830354316674911`.

**Corrected H2/H3 reading.** The registered tests are uninformative
about feedback relative to the persisting signal. Absolute effects are
bounded at the reported upper limits. Absolute routing-mediated readout
effects above about `0.015` SD are excluded under the tested conditions,
exploratorily. Attenuation is the strongest competing explanation for
the H2/H3 nulls. The original H3 classification remains inconclusive;
this addendum does not convert that registered classification into a
demonstrated zero effect. It does record that the registered H3 interval
is tight relative to the persisting signal.

The original go/no-go text that called H3 inconclusive without the
attenuation caveat is therefore incomplete. The recommendation to
conclude the pathway with qualified negative findings is unchanged.

## 2. F2 — odd/even natural-pattern decomposition

Sign convention: the natural contrast is desperation minus comparison.

Treatment odd cosine: `-0.020432142530348` `[−0.10510051, 0.06423623]`.
Treatment even cosine: `0.025923937936494112`.
Treatment absolute odd rank among 25 directions: **25** (smallest |odd|).

| Family | Mean odd | Mean \|odd\| | Mean even |
| --- | --- | --- | --- |
| isotropic | `0.13620292` | `0.15027461` | `0.06207121` |
| covariance-shaped | `-0.04640850` | `0.27642411` | `0.06760304` |
| lexical desperation | `0.24054049` | `0.24054049` | `0.06953276` |
| lexical relaxation | `0.11979702` | `0.20533416` | `0.06943343` |
| non-affective semantic | `-0.06992604` | `0.22145445` | `0.04644793` |
| discriminant | `0.01944843` | `0.15675740` | `0.04426794` |

All-controls mean even cosine: `0.05989271867384621`.

Arbitrary-sign families (isotropic, covariance-shaped, semantic) are not
used here as evidence for or against specificity. Sign-sensitive
comparison is restricted to sign-meaningful families. Lexical-desperation
draws share one sign and align with the natural contrast. The affect
direction's directional routing shift does not. That is stronger
evidence of a lexical natural routing contrast, not of affect-specific
pattern correspondence.

The original synthesis claim that treatment is less aligned than
isotropic and both lexical families is withdrawn as a family-level
specificity finding. The lexical-desperation comparison remains.

## 3. F3 — crossed topic × draw intervals

Family-level uncertainty uses crossed topic × shared-draw variance.
Topic-only intervals remain draw-conditional.

Natural-cosine crossed intervals:

| Family | Mean | Crossed 95% interval | Topic-only low |
| --- | --- | --- | --- |
| isotropic | `-0.13755086` | `[-0.337769, 0.062667]` | `-0.270432` |
| lexical relaxation | `-0.13483101` | `[-0.423006, 0.153344]` | `-0.251862` |
| lexical desperation | `-0.22415603` | `[-0.382856, -0.065456]` | `-0.381365` |
| covariance-shaped | `0.06365276` | `[-0.492149, 0.619455]` | `-0.019152` |
| non-affective semantic | `0.06231652` | `[-0.329898, 0.454531]` | `-0.021700` |
| discriminant | `-0.02927422` | `[-0.411240, 0.352691]` | `-0.108358` |

Of the original three "entirely below zero" natural-cosine claims, only
lexical desperation survives shared-draw variance. Isotropic and lexical
relaxation no longer exclude zero at the family level.

TVD crossed intervals all include zero. Isotropic TVD:
`[-0.000817, 0.043633]`.

Crossed H2/H3 family intervals, computed with the same estimator:

All six families have H2 B−C, H2 D−A and H3 odd crossed intervals that
include zero. Isotropic H3 odd: `[-0.039210, 0.048948]`.

## 4. F4 — positive-control history

No instrument-level specificity positive control passed. P2-F1 never
passed: integration-era FAIL, prospective numerical FAIL, and
relative-dose integrity FAIL. The isotropic sensitivity criterion shows
that routing moves, not that the design can detect a specific effect.
The lexical-desperation natural-pattern alignment is retrospective
mitigation only.

"Affect directions do not specifically modulate routing" cannot be
distinguished from "this design cannot elicit specific modulation at
this site, dose and window", except through that retrospective lexical
observation. Any manuscript must state this limitation. Claims must not
assert absence of affective feedback.

## 5. F5 — both signs

Treatment TVD at −k: `0.032633463541666664` `[0.00565898, 0.05960794]`.
Both-sign treatment TVD: `0.047943115234375`. Rank **12 of 25**.
Both-sign isotropic mean: `0.03705427381727431`.

## 6. F6 — incomplete-recovery pooling

The original synthesis statement that historical incomplete recovery is
"not pooled" is incorrect. Invocation 0000 of the FAIL-classified
recovery, commit `2214704`, supplies 4 of the 24 prompts. A descriptive
interim look at those 4 prompts preceded continuation. The ceiling was
then raised from `$5.00` to `$5.50`. The design was not changed, failed
launches left no raw data, and no prompt was measured twice.

## 7. F7 — heterogeneity

Per prompt, treatment TVD correlates with isotropic TVD at
`r = 0.649565528477405`. It does not correlate with the baseline
2nd–3rd routing margin (`r = -0.0100825803804569`). Heterogeneity
supports generic prompt-level sensitivity.

## 8. F8 — readout caveats

Fold-averaged T011 probes score discovery states in-sample. Out-of-fold
iteration-2 SD is reported above. The iteration-2 readout uses a
per-iteration probe. Probe interpretability in Huginn varies across
recurrent blocks (Lu et al. 2025). The readout–steering activation
cosine is `0.4192` at iteration 2.

## 9. F9 — governance chronology

- Accidental paid GPU launch from pytest: `$0.0014`; no scientific forwards.
- Execution across `2214704`, `b80f385`, `a9a4d83`, `fc0db53`, with diffs
  limited to lifecycle and supervision.
- Original packaging FAIL remains archived.

## 10. Claim limits

After these corrections, claims remain limited to: no evidence of
affect-specific routing modulation or routing-mediated feedback under
the tested single-shot conditions, with bounded absolute effects. The
record must not claim absence of affective feedback. Scaling is not
justified. Confirmation is not justified. IPR-04 remains FAIL until
F1–F4 are independently verified.

The reformulated R002 campaign is scientifically separate and does not
reinterpret these findings as success.
