# IPR-03 — Final Conditional Approval Verification

| | |
|---|---|
| Repository | `heyronith/routerinterp` |
| Review commit | `9e8b4d8d12b7888e78c93e3fe4b26e4e1bbf9ae1` (one commit after the previous review baseline `4682f35`) |
| Date | 2026-12-24 |
| Method | Code and artifact inspection. Repository tests run on a `git archive` copy. Independent $0 CPU checks with Modal launches replaced by in-process fakes. No repository changes, no paid computation, no sealed-test or evaluation-prompt data. |
| **Verdict** | **Conditions C1–C5 are met for launch. No blockers remain. The prospective evaluation may proceed at `9e8b4d8` under separate owner authorization.** IPR-03 stays **uncleared** until the run returns PASS and that result is independently verified. |

Labels: **[E]** established by code, artifacts or execution; **[A]** assumption or model.

---

## 1. Condition-by-condition verification

| Item | Status | Evidence |
|---|---|---|
| **C1 Dominance gate** | **Met** | `dominance.py` drops the half-nonzero rule. It requires the leave-one-out paired Student-t lower bound to stay > 0 at every dose, and at least 6 prompts where both treatment B−C and the paired difference are positive (`MIN_SUPPORTING_PROMPTS = 6`). `aggregate.py` applies it per dose. Tests cover sparse, single-prompt, null, adverse and genuine effects [E]. My extra checks: 6 flips with realistic control noise pass; 5 large flips fail on support alone [E]. |
| **C2 Power and outcomes** | **Met, with one labeling gap** | `power.py` gives dose-specific scenarios (6/8/12/24 flips; effect 0.04 at 0.6 and 0.08 above). It reports gate-by-gate and joint power under both cross-dose assumptions, and labels historical old-direction data separately from Jacobian assumptions [E]. `joint_power.json` reproduces exactly from code [E]. `outcomes.py` implements PASS / INCONCLUSIVE / FAIL, with numerical, integrity and scientific failure kept distinct, and forbids reruns, dose changes, prompt substitution and direction optimization [E]. End-to-end synthetic chunks give the expected class in all 6 cases [E]. **Gap:** see §2, R2. |
| **C3 Numerical preflight** | **Met; fail-closed on the production path** | Preflight is a separate invocation that runs only condition A on all 48 locked prompts. It then evaluates all 4,752 perturbations using production BF16 arithmetic, the production binary-search matcher and the actual matched scales. It archives state hashes, carried states, norms, cosines and matching errors (`preflight.py`, `worker.py`) [E]. Token position, iteration, direction, seed and requested-vector construction match the evaluation packs [E]. A breaching state makes the worker raise with `intervention_packs_executed: false` and the evidence preserved [E]. The supervisor launched **only** the preflight, then refused evaluation, both when the preflight result was not ok and when it raised [E]. |
| **C4 Minor findings** | **Met (one cosmetic residue)** | Directional-derivative wording, BF16 rationale, the B−C ≡ B−A note, C/D described as integrity checks, and the fixed-ensemble disclosure are all present [E]. `control_matching_complete` is now derived from the checks [E]. Routing reproduction is required for every pretrained treatment and control pack, in both the worker and the aggregate [E]. Per-dose summaries of reinjection survival, B−C, B−A, D−A and interaction are verified on synthetic chunks [E]. Residue: `scientific_gate_validated` and `raw_measurements_preserved` are still literal `True` in `aggregate.py` (O3). |
| **C5 Frozen inputs and ceiling** | **Met** | Direction SHA is `4dad340c…fe1e` [E]. No changes to partitions, calibration, integration records, thresholds (`ipr03_r1`/`r2` specs) or the remediation spec since `4682f35` [E]. Negative-result hashes are unchanged [E]. Amendment and artifact hashes match the files [E]. Cost: $11.83 projected including the $0.063 preflight; 13 sequential invocations; peak $13.63 ≤ $16 [E]. The stage and project ledgers both count preflight and evaluation reservations against the single $16 ceiling (campaign-prefixed IDs) [E]. Caching is not introduced [E]. |
| Tests | **Pass** | `test_ipr03_prospective.py` + `test_ipr03_calibration.py`: 45 passed [E]. No repository test covers a preflight failure or supervisor sequencing; my $0 checks cover both. |

---

## 2. Remaining items

### Mandatory blockers before launch
**None.**

### Required before IPR-03 clearance (at closeout; they do not block launch)

- **R1. Re-aggregate under the preregistered commit.** Launches do not record or verify the executing source commit (no git binding in `lifecycle.py` or `supervise.py`) [E]. Raw chunk measurements are preserved, so the fix is procedural: an independent re-aggregation of the archived raw chunks, using `aggregate.py`, `dominance.py` and `outcomes.py` as of `9e8b4d8`, must reproduce the reported outcome.
- **R2. Label power as conditional on numerical and integrity success.** This is not done. `joint_power.json` lists "P2-F2 numerical fidelity" and "A-D integrity" among `success_gates`, but `all_success_gates` power models only superiority, dominance, support and direction [E]. It changes no gate, spend or decision rule. Record the correction in the closeout as an erratum; do not edit the hashed files.
- **R3. Classify early stops.** If an evaluation chunk fails P2-F2 or integrity, the supervisor stops and writes an incomplete `aggregated_result.json` with no `outcome` field [E]. The closeout must classify it under the preregistered taxonomy (FAIL – numerical or FAIL – integrity).

### Optional improvements

- **O1** Defense in depth. The evaluation worker and `launch_prospective_campaign` do not check for a passed preflight; the `preflight_invocation_id` payload field is never read [E]. Only the supervisor enforces the order, and it does so correctly. Optionally have the evaluation worker check the preflight archive hash, and compare evaluation carried-state hashes with the preflight states.
- **O2** Record git HEAD and clean-tree status in each launch payload. This makes R1 automatic.
- **O3** Derive or rename `scientific_gate_validated` and `raw_measurements_preserved` in `aggregate.py`.
- **O4** State two points about the power model:
  - Its flip grid starts at 6, the support threshold. Below 6 flips, PASS depends on small positive shifts in prompts where expert 4 is already selected, which the model omits. Its support power is therefore conservative [A].
  - The preflight archives norms and cosines, not vectors. The vectors can be reconstructed from the archived states, direction, seed and matched scales; record this.

---

## 3. Risk disclosure for the owner (not conditions)

- **Most likely non-PASS outcome is INCONCLUSIVE.** Dose-0.6 all-gate power under the preregistered scenarios is 0.09 at 6 flips, 0.27 at 8, 0.62 at 12 and 0.96 at 24. Joint power is near these values because the low dose dominates [A]. These are assumptions; no Jacobian-direction pilot exists.
- **Preflight failure risk is low and cheap.** On the 16 archived calibration states, the production preflight (with actual matched scales) gives a minimum cosine at 0.6 of 0.9516, a 0.0016 margin [E]. Rescaling those states shows failures appear only at norm ≥ 140, and in most states only at norm ≥ 160 [E]. Combined with a lognormal fit to the 24 known state norms, the estimated P(preflight FAIL) is about 3% [A]. This **revises my earlier 13–27% estimate**, which assumed a pure norm threshold. A preflight FAIL costs about $0.06 plus settlement and ends this route as FAIL (numerical), with no dose change.
- **Cost overrun tolerance.** The final reservation fits under $16 if evaluation invocations average ≤ $1.20, against $0.98 projected (+22%) [E]. The 0.762 s/forward figure is a carried planning constant. The calibration campaign that used it settled at $0.95 against $1.78 projected [E], so an overrun is unlikely [A].

---

## 4. Verdict

**Conditions C1–C5 are implemented. No blockers remain. The prospective evaluation can proceed at commit `9e8b4d8` under separate owner authorization.**

- R1–R3 are required at closeout.
- O1–O4 are optional.
- IPR-03 is not cleared. Clearance requires an outcome of PASS on the actual run, confirmed by independent re-aggregation (R1).
- T013, sealed-test access and paid execution remain locked pending the owner's decision.

---

### Evidence (attached zip; all $0, CPU, run against a `git archive` copy of `9e8b4d8`)

- `verify_9e8b4d8.py` / `verify_9e8b4d8_output.json`: preflight on calibration states, a breaching state, worker stop, supervisor sequencing (fake launches), dominance edge cases, cost model.
- `verify_aggregate.py` / `verify_aggregate_output.json`: end-to-end aggregation and classification for PASS, INCONCLUSIVE, FAIL (scientific ×2, numerical, integrity), plus per-dose summaries.
- `preflight_margin.py` / `preflight_margin_output.json`: dose-0.6 margin and failure-risk estimate.
- `repro_power.py`: confirms `joint_power.json` reproduces exactly from code.
