# R001 — Scientific gates

**Campaign:** Functional State–Routing Feedback  
**Baseline:** `757192b268efcb27b96dabcf5f51b260d2aef567`  
**Status:** proposed criteria for later research-lead lock. Not derived from held-out results. No held-out results exist.

These gates are candidate thresholds for a later authorized pilot. They are not confirmatory locks. They are not applied to the previous campaign.

Uncertainty for later topic- or family-level claims uses clustered intervals. Exploratory intervals that include a threshold are inconclusive rather than successful. Nonsignificance alone is not evidence of absence.

## 1. Capability and measurement sensitivity

Before construct tests:

- discovery-family accuracy ≥ 0.70 after label counterbalancing
- mean absolute logit difference between correct and incorrect labels ≥ 0.20
- clamp-to-self and replay-to-self identities hold on the reused instrument
- realized interchange fidelity: post-intervention subspace cosine with the intended donor value ≥ 0.95

If these fail, later null results are **inconclusive due to inadequate measurement sensitivity**, not evidence against the mechanism.

## 2. Functional state validity

Pass only if all hold on the held-out family:

- bidirectional interchange changes the candidate score in the predicted direction
- the absolute held-out transfer effect exceeds both the same-condition donor control and the matched random-subspace control by a pre-specified margin of 0.25 discovery-score SD
- confound-specific donors with matched appraisal status do not reproduce the transfer
- full-state patching is reported as a diagnostic and does not replace the low-dimensional tests

## 3. Affect association

Separate from functional validity. Pass only if the independent battery in `CONSTRUCT_VALIDITY.md` succeeds on held-out families, including residual non-reducibility and discriminant affective contrast. Failure here blocks affect-feedback claims even if functional validity passes.

## 4. Specificity instrument validity

The intended pathway is: last decision-token end-of-core representation intervention at physical layer 19, recurrent iteration 0, before input reinjection → subsequent earlier-layer routing on the next recurrent iteration, with primary H1 measurement on layers 8–10.

A valid specificity positive control must use **that same cross-loop pathway**. Direct router-logit bias alone is insufficient, because it bypasses the representation-to-router link under test.

Proposed positive control:

1. Take a discovery item with a known routing difference caused by a pre-specified **input-content** contrast that the IFM and RARE literatures suggest routers do track.
2. Transfer that donor representation with the same interchange operator, site and next-iteration measurement window intended for the appraisal state.
3. Require a control-relative routing change on the next iteration, with mechanical fidelity and clamp/replay identities intact.

Router-logit manipulation may still be used as an engineering instrument check. It cannot by itself validate specificity of the scientific pathway.

## 5. H1 — routing modulation

H1 asks whether the identified state changes subsequent earlier-layer routing.

Proposed requirements:

- routing TVD or gate-mass change on the next iteration after interchange of the identified state
- superiority or at least a pre-specified control-relative margin against matched random-subspace interchange, confound-specific interchange, and same-condition donors
- the effect is measured on held-out items
- generic routing sensitivity is insufficient

Candidate margin: control-relative routing TVD ≥ 0.02, the previous registered isotropic instrument scale, now used only as a proposed sensitivity floor, not as a reused confirmatory threshold from the old campaign.

## 6. H2 — routing-mediated representation change

H2 requires both:

- B−C: representation change with free routing versus clamped routing
- D−A: replay of the treated routing pattern onto the baseline state

both relative to matched interchange controls, and replay must recover relevant aspects of the original downstream change.

Measurements use a comparable basis:

- immediate post-intervention end-of-core state at layer 19
- subsequent recurrent end-of-core states at iterations 1 and 2
- primary H2/H3 readout at end-of-core iteration 2
- the same appraisal score and residual-state cosine

Distinguish feedback from:

| Alternative | Distinguishing measurement |
| --- | --- |
| Residual propagation | C−A and same-condition interchange; effect present when routing is clamped |
| Attention | patch or freeze attention outputs on the next iteration as a diagnostic |
| Input reinjection | compare against a reinjection-preserving baseline; IFM injection can restore prompt information |
| Attenuation / path independence | trajectory of the candidate score across later iterations; an effect that vanishes by later iterations is attenuation, not sustained feedback |

## 7. H3 — directional feedback

H3 uses the odd component of the control-relative appraisal-score change after signed interchange. The even component is not directional feedback. A two-sided control-relative test precedes directional classification. Candidate directional reporting requires the odd-component interval to exclude zero and to exceed a pre-specified 0.15 discovery-score SD margin. These numbers are proposals for later lock.

## 8. Inconclusive results

A result is inconclusive, not negative, when:

- capability or fidelity floors fail
- the positive-control pathway is insensitive
- intervals span both a negligible region and the proposed margin
- clamp coverage is below the existing provisional 80% coverage rule

A result is negative for a gate when sensitivity is adequate and the pre-specified contrast fails.

## 9. Sequencing

Capability → functional identification → affect association → specificity positive control → H1 → H2 → H3.

Failure of functional identification stops the pathway. Routing experiments are not used to rescue an unidentified construct.
