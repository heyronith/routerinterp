# IPR-03 Remediation Amendment — Independent Scientific Review

| | |
|---|---|
| Repository | `heyronith/routerinterp` |
| Review commit | `4682f3505a49cf6d326a5122693c9a33d2f67710` (clean detached checkout) |
| Date | 2026-12-24 |
| Scope | Routing-Jacobian remediation of IPR-02 P2-F1/P2-F2; numerical-policy calibration; proposed prospective evaluation |
| Constraints observed | Read-only. No repository changes, no paid computation, no sealed-test access, T013 not authorized. Offline checks used only archived calibration/construction artifacts and the archived failed-campaign record. |
| **Verdict** | **APPROVED WITH CONDITIONS** — amendment acceptable in principle; prospective evaluation **not ready to execute** until M1–M3 are pre-registered and implemented. IPR-03 remains **uncleared**. |

Evidence labels used throughout: **[E]** established (verified in code, artifacts or by reproduction), **[A]** assumption (modelled, not measured), **[U]** unresolved hypothesis (only the prospective run can settle it).

---

## 1. Executive assessment

The amendment fixes the right things. The new direction is mechanistically targeted (gradient of expert-4 routing score through the recurrent pathway, same site and readout as the gate), the frozen artifacts are hash-bound, partitions were locked before calibration, the cost model is internally consistent, and the gate logic is mostly enforced in code rather than in prose.

Three problems would materially affect validity or expenditure if the evaluation ran as written:

1. **The "≥ half of prompts nonzero" dominance gate measures baseline prevalence of expert 4, not prompt dominance.** In the only real data available, nonzero B−C occurred where expert 4 was already selected (3/8) plus one flip. The gate can fail a genuine effect, and the stated power excludes it.
2. **The power figures are not Jacobian-direction evidence.** Mean 0.020 and SD 0.04298 come from the *old* correlational direction at dose 2.0 (n = 8, one flip prompt) and are applied unchanged to all three doses. Dose 0.6 is the likely failure point and has no supporting pilot.
3. **P2-F2 at dose 0.6 has a non-trivial chance of failing on a single high-norm evaluation prompt** (estimated 13–27% [A]), which would spend ≈ $11.76 to produce a numerical, not scientific, failure. A $≈0.05 condition-A preflight removes most of this risk.

None of these requires redesigning the experiment. They are pre-registration and gate-specification corrections.

---

## 2. Verification against the original requirements

### 2.1 IPR-02 P2-F1 (representation positive control)

| Requirement (IPR-02 l.62) | Status | Evidence |
|---|---|---|
| Direction designed to move expert *e* at layers 8–10 | **Met** [E] | `ipr03_remediation/jacobian.py`: objective = mean over layers 8–10 of σ(router logit, expert 4) at iteration 1, gradient w.r.t. iteration-0 carried state. Frozen = normalized mean gradient (cos 1.000 with unit mean gradient; per-prompt cos 0.68–0.92, none negative; pairwise median 0.755). |
| ≥ 8 prompts, ≥ 3 doses | **Met** (48 prompts, 3 doses) [E] | `prompt_partitions.json`; `ipr03_prospective/spec.py` `FROZEN_DOSES`. |
| ≥ 32 isotropic controls matched on *realized* norm | **Met** [E] | `CONTROL_SEED 20261223`, 32 PCG64 directions; `match_controls_on_realized_norm` binary search (5% tol.); aggregate checks `matched_on_realized_norm`. |
| Prompt-clustered 95% CI excluding 0 | **Met** [E] | `aggregate.py` paired Student-t over prompts; p2f1 = lower bound > 0 per dose; intersection–union across doses (FWER ≤ α). |
| Report reinjection survival, B−C, D−A, interaction | **Partly met** [E] | Survival now measured from real tensors (`engineering_model.py:171–205`; the former ×0.9 constant is gone). Per-realization D−A and interaction are in raw output, but `aggregate.py` does not summarize them (see m4). |

### 2.2 IPR-02 P2-F2 (BF16 realization)

| Requirement (IPR-02 l.63) | Status | Evidence |
|---|---|---|
| Archive realized norm and cosine for every intervention | **Met** [E] | Realized δ taken from the hook's pre/post tensors vs the float64 request; per-realization `accepted_dose` checked in `aggregate.py`. |
| Pre-registered minimum dose meeting ratio ≥ 0.95 and cosine ≥ 0.95 | **Met on calibration, unverified on evaluation** | Calibration minima (528 realizations/dose): 0.6 → cos 0.95286, ratio 0.9982; 1.125 → 0.98474; 2.0 → 0.99372; 0.25 fails (0.824). **Reproduced offline to 1e-9** (0.9528593778 vs reported …775) [E]. Evaluation prompts unseen — see M3. |
| Controls matched on realized deltas | **Met** [E] | As above. |

### 2.3 IPR-03 (F4 / C4 and related)

| Item | Status | Evidence |
|---|---|---|
| F4: P2-F1/P2-F2 as engineering gates before T013 | **Prepared, not passed** | Gates are coded; `PAID_EXECUTION_AUTHORIZED = False`, `PROSPECTIVE_EVALUATION_AUTHORIZED = False` in both specs [E]. |
| Negative results preserved | **Met** [E] | `preserved_hashes.json`: original engineering result `21d1db92…`, corrected natural contrasts `9f3c41f6…` — both match `sha256sum`. Aggregate writes `negative_aggregate_preserved`; worker writes `raw_measurements.json` before validation and `worker_failure.json` on failure. |
| Frozen direction | **Met** [E] | `sha256(policy_evidence/bf16_incumbent/direction.json) = 4dad340c…fe1e`, matches the frozen hash; worker refuses caller-supplied direction or doses. |
| Checkpoint provenance | **Met** [E] | `checkpoint_0119210`, manifest `9737e916…`, hub revision `f1321d52…`, native BF16, 286 tensors; `checkpoint_archive.json` lists 277 files. |
| Execution blockers from the R2 engineering audit (hardcoded outputs, no forward pass, self-rejection) | **Not re-observed on this path** [E] | Prospective worker loads `load_verified_path_c_engineering_model`, requires a flash backend, runs real A–D packs. The 41 tests in `test_ipr03_prospective.py` and `test_ipr03_calibration.py` pass on a `git archive` copy; none exercises the dominance gate. |

### 2.4 The four limitations the team asked me to adjudicate

**A. Topic separation.** All 48 evaluation topics occur among the 60 construction topics [E]. **Acceptable** for an engineering positive control: the question is whether a fixed direction moves routing more than matched noise, not whether it generalizes across topics. Condition: no topic-generalization claim may be made from this run (C5).

**B. Power.** The intersection–union rule is correct and conservative [E]. The reported joint power (0.699 independent / 0.887 correlated) is arithmetically right *given its inputs*, but:
- the inputs are from the old direction at dose 2.0 [E] and are applied to every dose [E];
- the planning mean (0.020) exceeds every observed old-direction mean (0.0158–0.0178) [E];
- at dose 0.6 the in-sample first-order score change is ≈ 0.014 against a mean selection margin of 0.233 [E], so flips may be rare at the lowest dose [A];
- the dominance gate is excluded from the power calculation [E].

My illustrative zero-inflated simulation [A] (flip effect ~N(0.14, 0.04), baseline expert-4 selection 0.375, nested flips) gives:

| Flip rate (0.6 / 1.125 / 2.0) | Joint P2-F1 | Joint P2-F1 + dominance |
|---|---|---|
| 0.04 / 0.075 / 0.13 | 0.044 | 0.011 |
| 0.08 / 0.15 / 0.27 | 0.349 | 0.097 |
| 0.15 flat | 0.824 | 0.359 |

The model is not evidence of the true power [U]; it shows that the result depends on the lowest dose and the dominance gate, which the planning numbers do not capture. Expansion to 64 topics being infeasible is accepted; it would not fix either driver.

**C. Causal and numerical validity.**
- *Jacobian appropriateness:* appropriate as a sensitivity-based positive control [E]. It targets a smooth surrogate (σ of the router logit) while the outcome is discrete top-2 mass; that gap is why low-dose flips may be rare, not a validity flaw.
- *Gradient verification:* weak but non-blocking (m1). The check is a central finite difference along the direction's own unit gradient; it cannot detect a projected or truncated gradient. 14/16 BF16 checks have relative error ≤ 0.05 (median 0.021, max 0.237); 2 passed only via the sign fallback (`jacobian.py:185`) [E]. Since P2-F1 tests efficacy directly, a mis-estimated gradient lowers power but cannot create a false pass.
- *BF16 retention:* justified because BF16 FlashAttention is the model under study. The claim that it was "the only eligible policy" is circular: baseline equivalence is measured against `bf16_incumbent` itself, and the other policies' top-2 identity (0.8125) is judged against it (m2) [E].
- *Doses:* selected on fidelity only, outcome-blind [E]. All are below 0.25 natural SD of the primary directions and inside the 2.82 L2 cap [E].
- *A–D estimand:* at the measured sites C ≡ A and D ≡ B by construction, so B−C ≡ B−A and the interaction term is identically 0 [E]. The gate is therefore a test of B−A routing mass versus matched noise. C and D act as integrity checks, not as a decomposition (m3).
- *Treatment/control comparability:* comparable [E]. Controls are matched on realized norm at the same site, token and iteration. The 32 controls are a fixed set shared across prompts and doses, so control-mean uncertainty is absent from the CI. In-sample, treatment first-order change is ≈ 40× the isotropic expectation (0.048 vs 0.0011 at dose 2.0), so this is negligible (Advisory).
- *Enforcement:* largely enforced in `aggregate.py` (frozen direction, doses, control count, A–D completeness, per-realization P2-F2, realized-norm matching, 48 unique prompts). Gaps: `routing_reproduction` is skipped when `None` (line 33; the worker does enforce it), and `control_matching_complete` (l.188) and `scientific_gate_validated` (l.229) are literal `True` (m4).

**D. Reproducibility and expenditure.** Frozen artifacts, checkpoint provenance, negative-result preservation and sequential reservation are verified [E]. The cost model is consistent: 1,584 forwards × 0.762 s + startup ≈ 1,377 s ≈ $0.980 per invocation; 12 invocations = $11.76; sequential peak $13.57 ≤ $16.00; 38% of the 3,600 s timeout [E]. The 0.762 s/forward figure was measured in calibration, not in clamp/replay packs [A]. The 62% timeout headroom covers that uncertainty.

---

## 3. Deficiencies

No **Critical** deficiencies.

### Major (must be resolved before execution)

**M1 — Dominance gate conflates baseline prevalence with prompt dominance.**
*Evidence:* `aggregate.py:168–175`: `half_nonzero = nonzero >= expected_prompts/2`, counted with exact `!= 0.0` on treatment B−C. In `pre_gate_artifacts/engineering_result_before_gate_validation.json`, baseline expert-4 mass is nonzero on 3/8 prompts, and nonzero B−C occurs exactly on those prompts (0.0007–0.0013) plus one flip prompt [E]. For a discrete top-2 outcome, a genuine effect concentrated on near-boundary prompts can fail this gate [A]. It is also untested and absent from the power analysis [E].
*Impact:* validity (false negatives unrelated to the estimand) and expenditure (≈ $11.76 likely spent on an uninterpretable FAIL).

**M2 — Power planning is not grounded in the Jacobian direction; interpretation of non-passes is not pre-registered.**
*Evidence:* `ipr03_calibration/spec.py:52–53` (`PLANNING_PAIRED_SD = 0.04297657332203357` equals the old direction's dose-2.0 paired SD in `p2f1_by_dose.json`; `PLANNING_PAIRED_MEAN = 0.020`) [E]; `joint_power.json` applies one (mean, SD) to all doses [E].
*Impact:* the most probable non-pass is "inconclusive at dose 0.6", and the repository does not say what that outcome means or forbids doing next.

**M3 — No preflight for P2-F2 on the evaluation prompts.**
*Evidence:* calibration minimum cosine at 0.6 is 0.95286, set by the largest-norm state (136.05). Per-state minimum cosine correlates with carried-state norm at r = −0.975 [E]. The 0.95 threshold is crossed at norm ≈ 140–147 [E, extrapolated]. Of 24 known carried-state norms, the maximum is 136.05 and 2 are ≥ 130 [E]. Estimated P(any of 48 evaluation prompts breaches at 0.6) ≈ 13–27% [A, lognormal tail]. Fidelity depends only on the carried state and δ, so it can be computed from condition A alone; my offline reproduction confirms this to 1e-9 [E].
*Impact:* expenditure (a full campaign spent on a numerical failure) and an avoidable forking path if doses were then changed post hoc.

### Minor

- **m1** Gradient verification is one-dimensional with a sign fallback (`ipr03_calibration/jacobian.py:185–200`); 2/16 BF16 checks pass only by sign. Describe it as "directional-derivative consistency", not "verified Jacobian".
- **m2** "Only BF16 eligible" is circular (the reference policy is itself). Restate the eligibility rationale as "retained as the model under study".
- **m3** Document that B−C ≡ B−A and interaction ≡ 0 at the measured sites, and that C and D are integrity checks.
- **m4** In `aggregate.py`, derive `control_matching_complete` and `scientific_gate_validated` from the checks, not as literals. Require `routing_reproduction` for non-fixture chunks. Summarize reinjection survival, D−A and interaction per dose, as IPR-02 requires.

### Advisory (optional)

- Condition A is recomputed in every pack: 4,752 redundant forwards, ≈ 25% of cost (≈ $2.9). Computing it once per prompt would also provide the M3 preflight.
- Add finite-difference checks along 2–3 random directions per prompt to detect a projected gradient (CPU-cheap on archived states).
- Note the fixed shared control set in the claim boundary.

---

## 4. Is the amendment scientifically acceptable?

**Yes, in principle.** The direction, site, doses, controls, statistics, freeze and provenance form a sound positive-control design for P2-F1/P2-F2. The deficiencies concern gate specification and pre-registration, not the core method.

## 5. Is the prospective evaluation ready for execution?

**No.** It becomes ready when M1–M3 are pre-registered (committed and hashed before any paid forward pass) and the m4 code fixes are in place with tests. Owner authorization is still required; this review does not grant it.

## 6. Conditions for IPR-03 clearance

| ID | Condition | Acceptance criterion |
|---|---|---|
| C1 (M1) | Replace the ≥ half-nonzero rule with an estimand-linked dominance check that does not depend on baseline expert-4 prevalence. Example: at every dose, the paired lower bound stays > 0 after leaving out any single prompt, plus a pre-registered minimum number of prompts with positive B−C. | Rule committed and hashed. Unit tests show (a) a sparse genuine effect on ≈ 6 of 48 prompts passes and (b) a single-prompt effect fails. The rule is included in the power analysis. |
| C2 (M2) | Re-state power with dose-specific assumptions, at least a range covering low dose-0.6 flip rates, including all gates. Label planning inputs as old-direction values. Pre-register outcome interpretation. | `joint_power.json` reports power by scenario with all gates. A pre-registered table maps PASS / INCONCLUSIVE (any dose's lower bound ≤ 0 with positive mean) / FAIL to consequences, explicitly forbidding re-runs, dose changes or prompt substitution after unblinding. |
| C3 (M3) | Add a condition-A-only P2-F2 preflight on all 48 evaluation prompts (or a pre-registered dose margin), with its consequence fixed in advance. | Preflight computes ratio and cosine for all 99 realizations per prompt (3 doses × 33 directions) from archived A states before any B–D pack. On breach, the run stops and records "P2-F2 not met at dose d" (or applies a pre-registered outcome-blind fallback). Spend before the stop point is ≤ one invocation reservation. |
| C4 (m4) | Fix aggregate literals and reporting gaps. | Tests show `aggregate_evaluation_chunks` fails on a non-fixture chunk lacking `routing_reproduction`, and reports reinjection survival, D−A and interaction per dose. |
| C5 | Claim boundary. | Results are described as an engineering positive control on topic-overlapping prompts; no topic-generalization claim. |
| C6 | Execution gate. | The prospective run executes under owner authorization within $16 with sequential reservation. P2-F1 and P2-F2 pass at all three doses under the C1 rule. Results are independently verified from raw measurements. Only then is IPR-03 C4 cleared. C1–C3 of IPR-03 remain separately open. |

## 7. Final verdict

**APPROVED WITH CONDITIONS.** The methodology amendment is accepted subject to C1–C5 before execution. The prospective evaluation is **not ready** until those conditions are met. IPR-03 remains **uncleared** until C6 is satisfied. T013 is not authorized.

---

### Appendix — reproduction

Run from outside the repository with `python -I`:

- `offline_checks.py` — direction/gradient statistics, BF16 fidelity reproduction on the 16 archived calibration states, norm–cosine relationship. Output: `offline_checks_output.json`.
- `power_sim.py` — illustrative zero-inflated power model with and without the dominance gate. Output: `power_sim_output.json`.

Inputs are archived calibration, construction and failed-campaign artifacts only. No evaluation or sealed-test data were accessed.
