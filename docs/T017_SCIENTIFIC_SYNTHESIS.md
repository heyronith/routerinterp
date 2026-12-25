# T017 — Scientific synthesis

**Task:** T017 scientific synthesis and research adjudication  
**Baseline:** `e5e75f65b8c37c172dd41c7888181d6042a01d58`  
**Additional expenditure:** `$0.00`  
**Paid execution:** disabled  
**Sealed test:** locked  
**IPR-03:** not cleared  
**Confirmatory protocol:** not activated  

This report synthesizes the archived exploratory campaign. It does not claim confirmatory significance, does not introduce post-hoc acceptance thresholds, and does not open the sealed test partition.

Reproduce:

```bash
PYTHONPATH=src:. python -m routerinterp.representations.t017
```

Machine-readable results: `execution_records/t017/`. Figures: `execution_records/t017/figures/`.

## 1. Evidence authentication

All six completed recovery invocations were rehashed against their archived scientific manifests and worker `evidence_hashes.json` files. Every listed file matched.

| Invocation | Execution SHA | Files verified |
| --- | --- | --- |
| `…recovery-gpu_0000` | `2214704aeedb1d6cf30323e938657baf1cd14c37` | 13 |
| `…recovery-gpu_0001` | `b80f38560b4b012bd297f119cd86ee72bdee0f3a` | 13 |
| `…recovery-gpu_0002` | `a9a4d830c81390fe2b2f64aca7f67064d0a5d794` | 13 |
| `…recovery-gpu_0003` | `fc0db5375f62d4382c6bb9e3df7b6016c1cde719` | 13 |
| `…recovery-gpu_0004` | `fc0db5375f62d4382c6bb9e3df7b6016c1cde719` | 13 |
| `…recovery-gpu_0005` | `fc0db5375f62d4382c6bb9e3df7b6016c1cde719` | 13 |

The 24 prompt-level records were collected from the six per-invocation `raw_measurements.json` files. Sample membership matches `select_exploratory_sample`: 24 desperation validation prompts, 12 hashed topics, record-id SHA-256 `2d2d87e6d7c7c8d4996dc49582febdb400e3b88310d6ee0771de2c16248b0f10`. No sealed-test record id is present.

Registered estimands were recomputed with `analyze_prompt_packs` from those 24 records. Primary means and classifications match the archived campaign `analysis.json`.

Numerical fidelity, over 1,200 packs:

- realized directional cosine minimum `0.99956668` against the registered floor `0.95`
- realized-norm ratio range `0.99546909` to `1.00397905` against the registered floor `0.95`
- prompt-level realized-norm matching complete on all 24 prompts
- cached condition-A self-checks passed on all 24 prompts

Mechanical intervention integrity, over 1,200 packs:

- C matched A, and D matched B, on the declared window
- condition-C TVD versus A was exactly `0`
- condition-D TVD versus A equalled condition-B TVD versus A
- B and C received identical realized perturbations

Mechanical integrity is required. It is not scientific replay.

The campaign executed at more than one commit. Analysis, estimand, natural-pattern and routing-measurement code did not change between `2214704` and `fc0db53`. Hash identity and estimand reproduction are the authentication criteria used here.

Historical original FAIL, incomplete recovery, failed continuation launches, and the accidental test launch remain archived. They are not pooled into the 24-prompt scientific sample.

## 2. Analysis classes

**Registered analyses** are the pre-specified exploratory estimands already implemented in `analyze_prompt_packs`: topic-level Student-t 95% intervals as primary uncertainty, bootstrap intervals as sensitivity only, family-mean control-relative contrasts, discovery-only natural correspondence, isotropic instrument classification at the registered TVD `0.02`, and scientific-replay summaries. Bootstrap results are not used as confirmatory tests.

**Retrospective sensitivity analyses** are labeled as such: leave-one-topic-out intervals, topic heterogeneity ranges, shared-draw summaries, pooled lexical contrasts, and treatment-versus-control replay comparison. These analyses do not create new acceptance thresholds. An interval that includes zero is not treated as a demonstrated null. An interval that excludes zero is not treated as a confirmatory rejection.

The complete feedback mechanism requires evidence supporting H1, H2 and H3. Each hypothesis is evaluated separately.

## 3. H1 — routing magnitude and natural-pattern specificity

### Evidence consistent with a routing effect versus baseline

Treatment TVD versus A has topic mean `0.06325277` and interval `[0.03268570, 0.09381983]`. All 12 topic means are positive, ranging from `0.00211589` to `0.16813151`. Leave-one-topic-out means remain between `0.05371834` and `0.06881067`, and every leave-one-topic-out interval excludes zero. The intervention therefore produces a detectable routing change relative to the unperturbed baseline.

The registered isotropic instrument classification is `instrument-sensitive` at mean isotropic TVD `0.04184469`, above the registered `0.02` threshold. The routing instrument is not insensitive.

### Evidence against affect-specific magnitude superiority

Registered family-mean control-relative TVD intervals include zero for every control family:

| Family | Treatment − family TVD | 95% interval | Family absolute TVD |
| --- | --- | --- | --- |
| isotropic | `0.02140808` | `[-0.00070859, 0.04352475]` | `0.04184469` |
| covariance-shaped | `0.00564745` | `[-0.03591003, 0.04720493]` | `0.05760532` |
| lexical desperation | `0.02327813` | `[-0.01855779, 0.06511405]` | `0.03997464` |
| lexical relaxation | `0.01073371` | `[-0.02716285, 0.04863027]` | `0.05251906` |
| non-affective semantic | `0.01797316` | `[-0.01288293, 0.04882925]` | `0.04527961` |
| discriminant | `0.01058790` | `[-0.01948010, 0.04065591]` | `0.05266486` |

Covariance-shaped and discriminant absolute TVD means are close to the treatment mean. Control families themselves produce routing TVD whose intervals exclude zero. Generic routing sensitivity is therefore a live explanation. The protocol states that generic routing sensitivity is insufficient for H1 support.

A retrospective pooled lexical contrast, treatment minus the eight lexical draws, has mean `0.01700592` and interval `[-0.02164829, 0.05566013]`.

### Natural-pattern specificity

Treatment cosine with the discovery-only natural pattern has mean `0.02969739` and topic-level interval `[-0.04895465, 0.10834942]`. Prompt cosines range from `-0.35120903` to `0.37847899`.

Family mean cosines:

| Family | Mean cosine | Treatment − family cosine | Interval |
| --- | --- | --- | --- |
| isotropic | `0.16724825` | `-0.13755086` | `[-0.27043203, -0.00466969]` |
| lexical desperation | `0.25385341` | `-0.22415603` | `[-0.38136542, -0.06694664]` |
| lexical relaxation | `0.16452840` | `-0.13483101` | `[-0.25186174, -0.01780028]` |
| discriminant | `0.05897161` | `-0.02927422` | `[-0.10835845, 0.04981001]` |
| covariance-shaped | `-0.03395537` | `0.06365276` | `[-0.01915177, 0.14645728]` |
| non-affective semantic | `-0.03261913` | `0.06231652` | `[-0.02169994, 0.14633298]` |

The treatment shift is less aligned with the natural pattern than the isotropic and both lexical families, and those three treatment-minus-family intervals lie entirely below zero. Discriminant cosine is numerically higher than treatment cosine. This is evidence against discriminant-pattern specificity under the tested conditions. It is not a confirmatory F-N2 decision.

### Shared control draws

Each ensemble family uses four directions that are shared across all 24 prompts. Draw-level summaries therefore use one topic-level mean per shared direction.

No shared covariance-shaped, lexical-desperation or lexical-relaxation draw has a treatment-minus-draw TVD interval excluding zero. One isotropic draw, one discriminant direction (`anxiety_versus_other_affect`), and two non-affective semantic draws have intervals excluding zero. Those draw-level exclusions are retrospective. They do not replace the registered family-mean contrasts, and they do not establish magnitude superiority against the family.

Four exploratory draws per ensemble are below the protocol planning target of 32. Tail-rank claims are not made.

## 4. H2 — routing mediation versus propagation under fixed routing

Registered control-relative contrasts on the iteration-2 independent readout:

| Contrast | Mean | 95% interval | Interpretation class |
| --- | --- | --- | --- |
| B − C, control-relative | `0.01817857` | `[-0.05783566, 0.09419281]` | registered H2 |
| D − A, control-relative | `0.03231727` | `[-0.04390656, 0.10854110]` | registered H2 |
| C − A, secondary | `0.09566938` | `[0.06406386, 0.12727490]` | secondary, not H2 support |

H2 support requires meaningful evidence from both B−C and D−A relative to matched controls. Both registered intervals include zero. Leave-one-topic-out analyses leave both intervals including zero in all 12 omissions. Topic means for B−C are positive on 5 of 12 topics and range from `-0.14346246` to `0.29337838`.

The secondary C−A interval excludes zero, and every leave-one-topic-out C−A interval excludes zero. The intervention changes the readout when routing is clamped to the unperturbed trajectory. That pattern is compatible with residual-stream or expert-computation propagation under fixed routing. It is not evidence that the routing change itself mediated the readout change.

Family-specific B−C and D−A intervals all include zero.

Scientific replay is evaluated separately from mechanical integrity. Treatment mean state cosine of D−A onto B−A is `0.72628225`. Readout sign agreement is `0.66666667` (16 of 24 prompts). A retrospective comparison finds control mean replay cosine `0.72865819` and treatment-minus-control cosine `-0.00237593` with interval `[-0.09318790, 0.08843603]`. Replay therefore does not reproduce the original downstream change more closely for treatment than for controls. Protocol interpretation: replay that diverges without reproducing relevant aspects of the original downstream change is insufficient support for H2.

## 5. H3 — directional and sign-symmetric feedback

Registered control-relative feedback:

| Component | Mean | 95% interval |
| --- | --- | --- |
| odd | `0.01336928` | `[-0.03158279, 0.05832135]` |
| even | `0.00480930` | `[-0.03780695, 0.04742554]` |

The odd component is the directional quantity. The even component is sign-symmetric bias and is not classified as reinforcement or suppression. Both intervals include zero. Leave-one-topic-out intervals include zero for every omission. Family-specific odd and even intervals all include zero. Topic-level odd means are positive on 6 of 12 topics.

The protocol requires a two-sided control-relative test before directional classification, and it forbids interpreting nonsignificance alone as evidence of absence. H3 is therefore **inconclusive** under the tested conditions. It is not classified as reinforcement, suppression, or a demonstrated zero effect. Confirmatory equivalence bounds of 0.1–0.2 natural readout SD remain unfinalized and are not applied here.

Stabilization was not a registered exploratory endpoint of this campaign and is not evaluated.

## 6. Lexical confounding and competing explanations

Several competing explanations remain live:

1. **Generic perturbation sensitivity.** Control families produce routing TVD of similar magnitude to treatment.
2. **Lexical confounding.** Lexical control directions produce higher natural-pattern cosine than the desperation treatment direction. The campaign already disclosed that F9 lexical specificity was not met.
3. **Discriminant overlap.** Discriminant affective directions produce similar TVD and higher natural cosine than treatment.
4. **Fixed-routing propagation.** C−A excludes zero while B−C and D−A control-relative intervals include zero.
5. **Imperfect scientific replay.** Mechanical D=B holds, but D−A does not closely recover B−A, and treatment replay is not distinct from control replay.
6. **Topic heterogeneity.** H1 TVD is positive in every topic but varies by nearly two orders of magnitude. H2 and H3 topic means change sign.
7. **Shared-draw uncertainty.** Four shared draws per ensemble leave family means sensitive to individual directions.
8. **Prior representation limitations.** T012 observational association was inconclusive and discriminant-pattern distinctness failed. The independent readout is distinct from the intervention direction (iteration-2 activation cosine `0.4192`) and is not claimed to be orthogonal.

These explanations are compatible with the archived measurements. They are not additional experiments.

## 7. What this synthesis does not do

- It does not activate a tagged confirmatory protocol.
- It does not open the sealed test partition.
- It does not clear IPR-03 or start IPR-04.
- It does not claim F-N2 PASS.
- It does not treat exploratory intervals as confirmatory tests.
- It does not authorize further paid execution.

Adjudication is in `docs/T017_GO_NO_GO_DECISION.md`.
