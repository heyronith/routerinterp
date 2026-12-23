# IPR-03 positive-control and numerical-precision remediation

Baseline: `4c462d3c1d1dc3107c315df764ca1ff54b8da1ea`.

Paid execution remains disabled. T013 was not started. The sealed
test partition was not accessed. Original negative results, the
failed P2-F2 gate, and the corrected natural contrasts are preserved.

## Student-t correction

paired_prompt_comparison replaced the Student-t critical value with 1.96 whenever SciPy was unavailable, and left two_sided_p unset. CI and the production GPU image do not install SciPy.
Intervals and p-values now use the Student-t distribution for n-1 degrees of freedom, including the no-SciPy fallback.
P2-F1 intervals below are regenerated from archived prompt
measurements. GPU forwards were not repeated.

- Dose 0.25: paired mean 0.017826, Student-t 95% CI [-0.024096, 0.059748], p=0.3481.
- Dose 1.125: paired mean 0.016916, Student-t 95% CI [-0.022086, 0.055917], p=0.3392.
- Dose 2.0: paired mean 0.015785, Student-t 95% CI [-0.020144, 0.051715], p=0.3334.

## One-prompt dominance

- At dose 2.0, prompt 5 contributes 0.977 of the summed B−C mass. The leave-one-prompt-out mean is 0.000465.
- 5 of eight evaluation prompts have baseline target-expert mass 0. The registered top-2 router therefore requires a discrete identity change before the target mass can move.
- On the dominant prompt, 4 of 32 isotropic controls also produce a nonzero target-mass change, including one control effect of 0.14323 against a treatment effect of 0.13997. The response is a near-boundary routing switch, not a direction-specific shift.
- At dose 2.0 the target expert entered top-2 on prompt indices [5]. Prompt 5 is the only prompt whose intervened profile admits expert 4 at layer 9. The neutral-prompt routing trace is missing, so baseline margins for that prompt cannot be read from the re-extracted archive.
- Already-selected prompts change target mass only slightly. Some unselected prompts change other experts without admitting the target expert.
- The expert-targeted direction is a population mean difference of iteration-0 states labeled by later routing. It is not the local Jacobian of post-reinjection routing at the evaluation states.

## Positive control

The proposed positive control uses the Jacobian of the subsequent
target-expert routing score with respect to the intervention-site
state, after reinjection and recurrent computation. Direction
construction, calibration and prospective evaluation use disjoint
discovery prompts. Fixture autograd matched a central finite
difference; the pretrained Jacobian was not executed.

## Magnitudes

On the 16 reserved calibration states, BF16 treatment and 32
isotropic-control realizations first all meet the 0.95/0.95
thresholds at L2 0.581. The operational BF16 grid is 0.60, 1.125 and 2.0. Dose 0.25 remains
below the fidelity thresholds. All three operational doses lie
inside 2.0 discovery SD of the frozen expert-targeted direction.
Jacobian-direction magnitudes remain pending pretrained construction.

## Numerical policy

Retain the existing BF16 policy until the controlled comparison is executed. Higher doses already meet BF16 fidelity. The P2-F1 failure is consistent with discrete routing margins and a non-Jacobian direction. Higher precision is not assumed to resolve P2-F1.
The comparison of BF16, selective FP32 and full FP32 remains
required. Fixture measurements are implementation checks only.
Higher precision is not assumed to resolve P2-F1, and
routing-effect size is not a policy-selection criterion.

## Statistical design

Inference remains prompt-clustered Student-t. Evaluation uses
48 prospective prompts.
Under the conservative archived paired SD, the approximate power
for a mean paired effect of 0.020 is 0.887.
Every accepted dose must pass; that intersection-union rule keeps
family-wise type I error at most 0.05.

## Proposed expenditure

Projected GPU cost $11.7684; timeout reservation $23.5367.

Stop for scientific review.
