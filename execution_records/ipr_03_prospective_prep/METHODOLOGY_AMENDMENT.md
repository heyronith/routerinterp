# IPR-03 prospective methodology amendment

Status: implemented, pending independent scientific review.

This amendment does not rewrite `RESEARCH_PROTOCOL.md`. It records
the reviewer-conditioned prospective evaluation design.

- Retain `bf16_incumbent` with FlashAttention.
- Retain BF16 to preserve the original model's computational policy.
- Freeze direction `4dad340cecfea858075426929631bd87d7b31cea35e6c0d21a5067f44ba8fe1e`.
- Freeze doses `[0.6, 1.125, 2.0]`.
- Preserve both 0.95 fidelity thresholds.
- Preserve 32 realized-norm-matched isotropic controls.
- Preserve complete A-D causal contrasts.
- Remove the half-nonzero dominance rule.
- Preregister the leave-one-prompt-out and six-prompt support gate.
- Replace the headline power estimate with dose-specific scenarios.
- Distinguish historical old-direction measurements from Jacobian
  direction assumptions.
- Preregister PASS, INCONCLUSIVE and FAIL outcomes.
- Require numerical preflight on all 48 evaluation prompts before
  B-D intervention packs.
- Describe gradient verification as directional-derivative consistency.
- Document that B-C equals B-A when C matches A at measured sites.
- Treat C and D as integrity checks.
- Disclose that inference is conditional on the fixed isotropic ensemble.
- Include preflight expenditure in the proposed $16 ceiling.
- Paid execution, sealed-test access and T013 remain unauthorized.
