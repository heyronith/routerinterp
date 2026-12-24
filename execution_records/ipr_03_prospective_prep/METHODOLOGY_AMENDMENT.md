# IPR-03 prospective methodology amendment

Status: proposed, pending independent external reviewer approval.

This amendment does not rewrite `RESEARCH_PROTOCOL.md`. It records
the calibrated prospective evaluation design for reviewer approval.

- Retain `bf16_incumbent` with FlashAttention.
- Freeze direction `4dad340cecfea858075426929631bd87d7b31cea35e6c0d21a5067f44ba8fe1e`.
- Freeze doses `[0.6, 1.125, 2.0]`.
- Preserve both 0.95 fidelity thresholds.
- Preserve 32 realized-norm-matched isotropic controls.
- Preserve complete A-D causal contrasts.
- Distinguish prompt-level independence from topic-level independence.
- Evaluation prompts remain disjoint from construction and calibration.
- All evaluation topics were represented during direction construction.
- Disclose below-target joint power and the planning assumptions.
- Assessed expansion from 48 to 64 evaluation topics.
- Retain 48 locked evaluation prompts because 64 independent
  topics are unavailable without breaking prospective separation.
- Preserve complete raw measurements before scientific gate validation.
- Authorize sequential invocation reservations under a proposed
  $16 cumulative campaign ceiling.
- Paid execution, sealed-test access and T013 remain unauthorized.
