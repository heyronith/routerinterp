# T017 — Go / no-go decision

**Task:** T017 scientific synthesis and research adjudication  
**Baseline:** `e5e75f65b8c37c172dd41c7888181d6042a01d58`  
**Additional expenditure:** `$0.00`  
**Recommendation status:** evidence-based recommendation for research-lead audit  
**Confirmatory protocol:** not activated  
**Sealed test:** locked  
**IPR-03:** not cleared  

This document evaluates three decisions. It does not implement another experiment.

## Decision criteria used

The research question asks whether later-layer affective representations can causally modulate earlier expert routing on later recurrent iterations, and whether that routing change then modifies the representation trajectory.

The protocol requires evidence supporting H1, H2 and H3 for the complete feedback mechanism. Affect-specific H1 claims require more than generic routing sensitivity. H2 support requires both B−C and D−A relative to matched controls, together with replay that reproduces relevant aspects of the original downstream change. H3 requires a two-sided control-relative test before directional classification, and nonsignificance alone is not evidence of absence.

T017 is authorized as synthesis and adjudication. Historical roadmap text that described T017 as a tagged confirmatory protocol lock is not activated by this task. No post-hoc acceptance threshold is introduced.

## Evidence for and against each hypothesis

### H1

**For.** Treatment routing TVD versus baseline is positive, with a topic-level interval that excludes zero, positive means in all 12 topics, and leave-one-topic-out stability of that baseline contrast. The routing instrument is sensitive: isotropic mean TVD exceeds the registered `0.02` classification threshold.

**Against.** Registered control-relative TVD intervals include zero against all six control families. Covariance-shaped and discriminant absolute TVD are close to treatment TVD. Natural-pattern cosine is near zero, its topic interval includes zero, and treatment is less aligned with the natural pattern than isotropic and both lexical families, with those contrast intervals entirely below zero. Generic routing sensitivity and lexical or discriminant overlap remain sufficient competing explanations.

**Exploratory reading.** H1 as a baseline routing-change claim is compatible with the data. H1 as affect-specific routing specificity is not supported under the tested conditions.

### H2

**For.** Mechanical clamp and replay integrity hold. The intervention changes the independent readout relative to baseline when routing is free or clamped, as shown by the secondary C−A contrast.

**Against.** Both registered control-relative H2 contrasts, B−C and D−A, have intervals that include zero, including every leave-one-topic-out omission. Scientific replay cosine is `0.72628225` and sign agreement is 16/24. Treatment replay is not closer to the original change than control replay. Protocol rules treat routing changes without control-relative mediation on both B−C and D−A, and replay that diverges without reproducing the original downstream change, as insufficient H2 support.

**Exploratory reading.** H2 is not supported under the tested conditions. The C−A result is evidence of readout change under fixed routing, not of routing mediation.

### H3

**For.** The odd and even estimators are defined, archived, and numerically small. Some topics show positive odd means.

**Against.** Both registered control-relative intervals include zero, including every leave-one-topic-out omission and every family-specific interval. Directional classification therefore does not proceed.

**Exploratory reading.** H3 is inconclusive. The data do not support reinforcement or suppression, and they do not demonstrate a practically zero effect.

## Evaluation of the three decisions

### Proceed to confirmation

This decision would lock confirmatory endpoints and prepare IPR-04 review of a confirmatory protocol. It is not supported.

The complete mechanism is not supported: H1 specificity is not shown, H2 is not supported, and H3 is inconclusive. Confirmatory H1/F-N2 magnitude superiority is a locked confirmatory requirement, not an exploratory PASS. The exploratory campaign used four draws per ensemble rather than the planning target of 32. Proceeding would convert an unsupported exploratory pattern into a confirmatory test of the same hypothesis.

### Reformulate the scientific hypothesis

This decision is available to the research lead. The archived data still contain a baseline routing change, instrument sensitivity, and a C−A readout change under clamped routing. Those observations could motivate a different question, for example generic perturbation routing or residual-stream propagation without routing mediation.

Reformulation would be a new hypothesis, with new estimands, controls and claim limits. T017 does not design or authorize that work. Reformulation is not a substitute for confirmation of the current three-hypothesis mechanism.

### Conclude the current experimental pathway with qualified negative findings

This decision treats the current pathway as complete for the tested hypothesis. The qualification is required: the sample is 12 validation topics; ensembles have four shared draws; H3 remains inconclusive rather than demonstrated absent; nonsignificance is not converted into a zero-effect proof; and no sealed-test claim is made.

The negative findings are nevertheless specific. Under the tested dose, window, sample and controls, the archived evidence does not support affect-specific routing specificity, routing-mediated readout change, or directional feedback. The observed patterns are compatible with generic routing sensitivity, lexical or discriminant confounding, and propagation under fixed routing.

## Recommendation

**Conclude the current experimental pathway with qualified negative findings.**

Do not proceed to confirmation. Do not activate a tagged confirmatory protocol. Do not open the sealed test partition. Do not start another experiment under this task.

Reformulation remains a research-lead option if a different scientific question is later authorized. It is not recommended as a continuation of the current H1–H3 confirmatory sequence on the present evidence.

## Governance conditions preserved

- Historical FAIL, incomplete-recovery, failed-continuation and accidental-launch records remain in place.
- Cumulative settled spend remains `$4.71774525` of the `$5.50` ceiling. T017 added `$0.00`.
- Paid execution remains disabled.
- Pytest GPU launch is fail-closed even if paid environment flags are reintroduced.
- IPR-03 remains uncleared.
- The sealed test partition remains locked.
- IPR-04 has not been started. The evidence package is prepared for later independent review after research-lead audit.

Stop for research-lead audit.
