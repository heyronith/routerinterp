# IPR-03 relative-dose methodology amendment

Status: implemented, pending independent pre-launch review.

This amendment does not rewrite `RESEARCH_PROTOCOL.md`.

- Campaign identity `IPR-03-relative`.
- Derive relative doses from median `88.1645599993365`.
- Register full-precision relative doses `[0.0068054556162307775, 0.012760229280432708, 0.022684852054102592]`.
- Do not register rounded percentages.
- Freeze direction `4dad340cecfea858075426929631bd87d7b31cea35e6c0d21a5067f44ba8fe1e`.
- Preserve BF16 FlashAttention, 32 controls, realized-norm matching,
  A-D contrasts, statistical gates and both 0.95 thresholds.
- Retain all 48 evaluation prompts with exposure disclosure.
- Quantify relative doses against the historical natural-range cap.
- Do not clip or silently relax the range constraint.
- Require authenticated preflight and carried-state consistency.
- Preserve historical negative results and never pool experiments.
- Preregister the terminal decision rule and one-attempt stop.
- Preserve the proposed $16 ceiling pending revised verification.
- Paid execution, sealed-test access and T013 remain unauthorized.
