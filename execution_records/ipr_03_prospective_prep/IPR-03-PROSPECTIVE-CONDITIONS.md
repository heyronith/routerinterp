# IPR-03 — External Review Conditions

Baseline: `4682f3505a49cf6d326a5122693c9a33d2f67710`.

Independent reviewer verdict: APPROVED WITH CONDITIONS.

This archive records the mandatory reviewer conditions supplied for
prospective-evaluation closeout. It is the review text used as the
authorization for the implementation package. It is not a completed
post-implementation review.

## 1. Dominance gate — M1

Remove the requirement that at least half of prompts exhibit nonzero B−C.

Replace it with an estimand-linked robustness gate at every dose:

- The paired Student-t 95% lower confidence bound remains positive after excluding any single evaluation prompt.
- At least six distinct prompts exhibit both positive treatment B−C and positive treatment-minus-mean-control paired differences.

Preregister this rule before evaluation. Test sparse genuine effects, single-prompt dominance, null effects and adverse effects.

## 2. Statistical power and outcome interpretation — M2

Replace the existing headline power estimate with dose-specific scenario analyses, including plausible low-dose routing-flip frequencies, cross-dose dependence and every proposed statistical success gate.

Explicitly distinguish historical old-direction measurements from assumptions about the new Jacobian direction.

Preregister the following outcome classification:

- PASS: all numerical, integrity, superiority and dominance gates pass.
- INCONCLUSIVE: technically valid results with positive but insufficiently supported effects.
- FAIL: numerical, integrity or directional-effect requirements are not met. Distinguish numerical failure from scientific failure.

No post-unblinding reruns, dose changes, prompt substitutions or direction optimization.

## 3. Numerical preflight — M3

Before any B–D intervention packs, execute condition A for all 48 locked evaluation prompts.

Using the authentic carried states, evaluate all 4,752 planned treatment and control perturbations across the three doses.

Use the exact production BF16 arithmetic and realized-norm matching algorithm, including actual matched control scales rather than nominal-dose approximations.

Archive state hashes, requested and realized perturbations, fidelity measurements and control-matching errors.

If any registered numerical requirement fails, stop the campaign before intervention execution. Preserve all evidence. Do not change doses or substitute prompts.

Preflight expenditure must remain within one invocation reservation and count toward the $16 cumulative campaign ceiling.

## 4. Minor findings

- Describe gradient verification as directional-derivative consistency rather than complete Jacobian verification.
- Explain BF16 retention as preservation of the original model's computational policy.
- Document the algebraic equivalence of B−C and B−A at the measured routing sites.
- Explain that C and D provide integrity checks rather than independent evidence of representation–routing interaction.
- Derive aggregation validation flags from actual checks.
- Require routing-reproduction evidence for every pretrained pack.
- Summarize reinjection survival, B−C, D−A and interaction per dose.
- Disclose that statistical inference is conditional on the fixed shared isotropic control ensemble.

## 5. Execution and reproducibility

Preserve the frozen direction, 48 evaluation prompts, three doses, both 0.95 fidelity thresholds and original negative results.

Retain the established sequential reservation, monitoring, artifact preservation, termination and billing safeguards.

Include the preflight in the revised expenditure calculation.

Baseline-forward caching is optional and should only be introduced if equivalence can be demonstrated without compromising reproducibility.

Archive the external review and supporting evidence. Produce a condition-by-condition acceptance matrix covering C1–C6, distinguishing pre-launch compliance from unexecuted scientific gates.

Commit and hash all methodological amendments before any paid forward pass.

Paid execution, sealed-test access and T013 remain locked.
