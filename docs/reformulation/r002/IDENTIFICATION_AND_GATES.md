# R002 — Revised causal identification and scientific gates

**Campaign:** Functional State–Routing Feedback  
**Baseline:** `6e550f529e2b9a12f9ec834fbd0d1601f93a0e53`  
**Status:** corrected procedure. Not executed.  
**Supersedes for this campaign:** R001 identification and gate wording
where R002 explicitly corrects it. R001 files remain historical.

Candidate-state selection does not use router outcomes.

## 1. Mechanical fidelity is not functional validation

Immediate donor-projection transfer shows that the interchange operator
wrote the intended subspace value. That is mechanical fidelity. It is
not evidence that the subspace is the functional appraisal state.

## 2. Functional identification requirements

All of the following are required:

1. Pre-specified behavioral counterfactual predictions from
   `HYPOTHESES.md`.
2. Bidirectional interchange on held-out families.
3. An independent downstream readout, not the interchange coordinate
   itself.
4. Full-state patching as a diagnostic upper bound, not a substitute
   success criterion.
5. Realized-displacement-matched control interventions.
6. Necessity tests: removing the candidate projection should impair the
   predicted contrast.
7. Sufficiency tests: restoring the candidate projection should recover
   the predicted contrast relative to matched controls.
8. Tests against dormant-pathway explanations: output change without
   transfer of the intended subspace value is a faithfulness failure.

Discovery uses only discovery families. Held-out families are not used
to choose the subspace, layer, or readout.

## 3. Routing and feedback methodology

- Specify a natural, representation-level cross-loop specificity
  positive control. Evaluate it on a sample independent of the sample
  used to discover the control contrast.
- Direct router-logit bias is an engineering check only. It bypasses
  the representation-to-router link.
- Measure feedback after the first complete recurrent transition, not
  only at iteration 2.
- Measure subsequent iterations for persistence.
- Distinguish controlled routing contributions (clamp/replay) from
  natural causal mediation.
- Preserve full downstream routing coverage.
- Do not interpret asymmetric donor swaps as equal-and-opposite
  interventions without a separate justification. Threatened-to-safe
  and safe-to-threatened transfers are reported separately.

## 4. Revised gates

Capability and mechanical fidelity remain prerequisites. If they fail,
later nulls are inconclusive.

Functional validity requires held-out bidirectional transfer of the
independent readout, superiority to same-condition, random-subspace,
confound-specific and displacement-matched controls, successful
necessity and sufficiency tests, and a dormant-pathway diagnostic that
does not show output change without subspace transfer.

Affect association remains a separate battery.

H1 requires a passed cross-loop positive control, then held-out routing
change after the first complete recurrent transition, relative to
matched interchange controls.

H2/H3 require full downstream routing coverage, measurement after the
first complete transition, persistence checks on later iterations, and
separation of clamp/replay contributions from natural mediation.
Iteration-2 readout remains a persistence measurement, not the first
feedback measurement.

## 5. Stop rules

Stop if identification contrasts collapse onto relevance, loss,
uncertainty, lexical form or action; if held-out bidirectional transfer
fails; if dormant-pathway tests fail; or if the capability floor fails.
Do not use router outcomes to rescue an unidentified state.
