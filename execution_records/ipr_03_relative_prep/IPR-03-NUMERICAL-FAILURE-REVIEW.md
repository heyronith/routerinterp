# IPR-03 — Numerical Failure and Research Continuation Review

| | |
|---|---|
| Repository | `heyronith/routerinterp` |
| Review commit | `cc0a880148f1063a5c9720e5c832c31d1afbaeb8` (execution baseline `9e8b4d8`) |
| Date | 2026-12-24 |
| Method | Inspection of `execution_records/ipr_03_prospective/production/`. Exact offline reproduction of the failure with the production preflight code. $0 CPU analysis of archived condition-A states and archived calibration states. No routing outcomes exist; none were computed. No repository changes, paid computation, sealed-test access or T013. |
| **Recommendation** | **Continue through a scientifically distinct methodology:** a separately preregistered, relative-dose (scale-equivariant) BF16 intervention experiment, with narrowed claims and a hard stop rule. |

Labels: **[E]** established by artifacts, code or reproduction; **[A]** assumption or model.

---

## 1. Executive adjudication

- **Classification.** The preregistered FAIL (numerical) stands and is correctly classified. It carries **no information about P2-F1 or the central hypothesis**: no intervention pack ran, and the archives contain no routing quantities [E].
- **Cause.** The lowest preregistered dose (0.6 L2) sits at the BF16 resolution limit of Huginn's carried state. It is only 2.4–5.1× the state's own BF16 rounding-noise floor [E]. The failure is fundamental for that regime and affects any dense direction. The treatment did not pass for structural reasons: it passed on the failing prompt by 0.002 [E].
- **Root design error.** Doses were absolute L2 values. Both BF16 resolution and the pre-norm router are scale-relative, so the absolute dosing was mis-specified on numerical and causal grounds [E].
- **Remedy.** A relative-dose design keeps the original computational policy, every acceptance threshold and the median absolute dose. On archived states it passes every realization with margin (minimum cosine 0.977, against prompt-dependent 0.943–0.987 under absolute dosing) [E].

---

## 2. Failure verification

| Fact | Evidence |
|---|---|
| 48 prompts, 4,752 perturbations; 144/144 treatments pass | `preflight_archive.json` [E] |
| Failing prompt: `ep-discovery-anxiety-…` (index 0). Its carried-state norm, **150.45**, is the highest of all 72 known states (next 133.1; previous maximum 136.05). 30/32 controls fail at 0.6 (cos 0.9434–0.9498); treatment 0.9520 | `carried_states.json`, `classification.json` [E] |
| Reproduced exactly: 30 failures, maximum cosine difference 3e-16 | `diagnose_preflight_failure.py` [E] |
| Doses 1.125 and 2.0 pass on all prompts (minimum cosine 0.980 and 0.993) | archive [E] |
| Outcome blinding intact. Condition A returned only the carried state; the archives contain no routing or expert-mass fields | `engineering_model.py:586–630`; grep of archives [E] |
| Fail-closed; no relaunch; app STOPPED; measured $0.05078 | `closeout.json`, `gpu_termination.json` [E] |

My earlier estimate of preflight risk (≈ 3%) understated the tail: the failing state lies beyond every previously observed norm. The preflight did its job, saving about $11.7.

---

## 3. Q1 — Fundamental or construction-specific?

**Fundamental for small absolute doses in BF16. It is not specific to the isotropic controls.**

| Measurement (failing state, dose 0.6) | Treatment | Isotropic controls |
|---|---|---|
| Participation ratio (of 1,536 dims) | 447 | 513 |
| Energy share on top-decile \|x\| coordinates | 10.1% | 10% |
| Coordinates receiving < ½ BF16 ulp (erased or inflated) | 34.0% | 33.9% |
| Median \|δᵢ\| / ulpᵢ | 0.85 | 0.86 |

- The treatment is as dense as the controls, and its quantization profile is the same [E]. Across the 48 evaluation states, treatment and mean control cosines differ by ≤ 0.0003 at every dose [E]. The treatment's pass and the controls' failure on prompt 0 are sampling variation around a shared expected cosine of about 0.95.
- Fidelity is governed by **relative dose** δ/‖x‖. Across 64 states, the minimum control cosine correlates with relative dose at r = 0.95 [E]. BF16 resolution is relative (8-bit mantissa).
- Dose 0.6 is 2.4–5.1× the state's BF16 rounding-noise floor (√Σulp²/12 ≈ 0.25 on the failing state) [E]. The model already incurs noise of that size at every BF16 cast, so low-dose effects there are barely identifiable.
- The state is heavy-tailed (kurtosis 147; top 1% of coordinates hold 38% of energy) [E]. This raises the noise floor but does not create a treatment/control asymmetry.
- **What is construction-specific** is the absolute L2 dose definition. Under the same fixed dose, high-norm prompts receive half the relative perturbation of low-norm prompts. The router reads a GroupRMSNorm-normalized state (`runtime/moe.py`, `attention.py`: pre-norm) [E], so the original design also pooled causal effects across a 2× range of effective dose [A: effects scale roughly with relative displacement after injection decay].

---

## 4. Q2–Q4 — Competing approaches

| Approach | Causal validity | Keeps BF16 policy | Numerical evidence ($0, archived states) | Est. compute | Verdict |
|---|---|---|---|---|---|
| **R. Relative-dose additive intervention.** δ = ρ‖x‖u, with ρₖ = original doseₖ / calibration median norm (88.16) = 0.681%, 1.276%, 2.268%. P2-F2 thresholds, controls, statistics and gates unchanged | Higher than the original: matches the pre-norm readout; homogeneous effective dose; estimand = effect per relative displacement | Yes | Calibration states (design basis): 0 failures out of 528 per level; min cos 0.979 / 0.992 / 0.997. Retired evaluation states (diagnostic only): 0 / 1,584 per level; min cos 0.977 [E]. Median absolute dose on evaluation states ≈ 0.62 vs 0.60; range 0.52–1.02 [E] | ≈ $11.8 (19,056 forwards incl. preflight); ≈ $8.9 if condition A is computed once per prompt | **Recommended** |
| Q1. Lattice-exact perturbations (the realized BF16 vector is the intervention) | Valid. Realized controls stay near-isotropic (top-decile share 10.8% vs 10%; correlation with ulp 0.01) [E] | Yes | Exact by construction, but drops the per-control cosine criterion | ≈ $11.8 | Not recommended: reads as threshold relaxation and is unnecessary given R |
| Q2. Sign-flip (profile-matched) controls | Stronger null for orientation specificity; changes the estimand | Yes | Calibration min cos 0.955; failing state 0.951 (diagnostic) [E]: still at the limit | ≈ $11.8 | Not recommended: does not fix the numerics |
| Q3. Stochastic rounding / dither | Adds dose-dependent noise that differs between treatment and controls | Yes | — | ≈ $11.8 | Not recommended |
| P1. FP32 (or mixed) precision | Faithful interventions at any dose, but a different model at the measured sites: top-2 identity 0.8125 vs BF16 in calibration [E] | **No** | Noise floor about 10⁵× lower [E] | ≈ $17.7 (1.5× runtime; above the $16 ceiling) | Only as a later, separately labeled robustness study |
| P2. FP32 "island" at the intervention only | Downstream BF16 casts re-quantize the perturbation | Partly | — | — | Ineffective |
| N. Natural-unit directional patching | Valid, but a different construct: 2.0 L2 is < 0.25 natural SD [E] | Yes | Far above the noise floor | ≈ $12 | A later scientific experiment, not a positive-control rescue |
| L. Router logit-bias check | Tests the A–D pipeline only, not representations | Yes | — | ≈ $0.5 | Optional; integrity checks already cover it |

**Why R is not "simply increasing doses."** The median absolute dose is unchanged (0.62 vs 0.60 L2). High-norm prompts receive more and low-norm prompts less. The grid comes from non-evaluation (calibration) data, and every threshold, control rule and gate is unchanged. What changes is the estimand, from absolute to relative displacement, and that change is motivated by the architecture and by BF16 arithmetic rather than by any outcome.

---

## 5. Q3 — New experiment or post-hoc rescue?

R qualifies as a **new preregistered experiment** only if all of the following hold:

1. **Outcome blinding.** No P2-F1 or routing outcome has been observed on the evaluation prompts. This currently holds [E].
2. **Mechanistic motivation.** The change follows from an outcome-independent mechanism: relative BF16 resolution and the pre-norm router [E].
3. **Estimand change, not criterion change.** P2-F2 thresholds (0.95/0.95 for every realization), the 32 realized-norm-matched controls, the frozen direction `4dad340c…`, the statistics and the PASS/INCONCLUSIVE/FAIL rules are all unchanged.
4. **No exclusions.** All prompts are included, the failing prompt among them. ρ is fixed from calibration data before any new preflight.
5. **Prompts.** Fresh evaluation prompts from the same frame are preferred. Reusing the 48 is permissible because only outcome-blind numerical states were observed, provided the reuse is disclosed and the diagnostic result in §4 is not used as a gate.
6. **Separate record.** The successor has new hashed artifacts, its own authorization and ceiling, and its own independent pre-launch review. It is reported separately; the original prospective result remains **FAIL (numerical)** permanently, and the two are never pooled.

**These would be impermissible rescues:**
- raising 0.6 under absolute dosing;
- dropping the 0.6 dose;
- excluding or rerunning prompt 0;
- redrawing the 30 controls;
- lowering 0.95;
- switching to Q1 on the same run.

---

## 6. Q5 — Is continuing with Huginn justified?

**Yes, conditionally.**

- **For:**
  - Compute is cheap (≈ $12 per campaign; this campaign cost $0.05; calibration $0.95).
  - The Path-C runtime, clamp/replay, preflight and fail-closed supervision have now run end-to-end on the real BF16 checkpoint.
  - The failure has a principled, numerically verified remedy.
  - There is no evidence against the hypothesis.
- **Against:**
  - Heavy-tailed, high-norm carried states.
  - Numerically fragile routing at the measured sites (19% top-2 change across precision policies).
  - Sparse baseline selection of expert 4.
  - Repeated remediation cycles: the binding cost is review cycles, not dollars.
  - Low power at low flip counts (§2 of the previous review) remains [A].
- **Architecture replacement** would discard the looped-MoE premise and requires a new runtime, extraction and calibration. That is not justified while a cheap, distinct and numerically sound design remains untested.
- **Termination** is premature: the failure is numerical and remediable.

---

## 7. Recommendation and conditions

**Continue through a scientifically distinct methodology: the relative-dose BF16 experiment (R), with narrowed claims.**

| # | Condition |
|---|---|
| 1 | Preregister the relative-dose design. ρ = (0.681%, 1.276%, 2.268%) from the calibration median, recorded with its derivation. Thresholds, controls, direction, statistics and gates unchanged. Satisfy §5 items 1–6. |
| 2 | Keep the numerical preflight as a fail-closed gate on all evaluation prompts. |
| 3 | Narrow the claims: a Huginn BF16 engineering positive control at relative displacements ≥ 0.68%; no claims below that, no topic generalization, no transfer to other precision policies. |
| 4 | **Stop rule, fixed in advance.** Numerical FAIL → terminate the Huginn representation-intervention pathway. Scientific FAIL → the positive control has failed; choose between architecture replacement and termination. INCONCLUSIVE → no rerun, report as such. One attempt only. |
| 5 | New owner authorization and ceiling (≈ $12 projected), and an independent pre-launch review of the implementation. |

---

## 8. Preserved negative results

The following remain permanent and must be cited by any successor:

- IPR-02 P2-F1 and P2-F2 failures (old direction; engineering result `21d1db92…`; corrected natural contrasts `9f3c41f6…`).
- Calibration ineligibility of the 0.25 dose.
- **IPR-03 prospective FAIL (numerical)** (`classification.json`).

None of these is evidence against the central research hypothesis; the last is evidence against small absolute-dose interventions in BF16. P2-F1 remains untested. IPR-03 remains uncleared, and T013 is not authorized.

---

### Evidence (attached; $0, CPU, `git archive` of `cc0a880`)

- `diagnose_preflight_failure.py` / `diagnose_output.json`: exact reproduction, quantization mechanism, relative-dose law, treatment/control asymmetry, Q1 anisotropy, Q2 sign-flip controls.
- `relative_dose_feasibility.py` / `relative_dose_output.json`: relative-dose fidelity on calibration states (design basis) and retired evaluation states (diagnostic).
