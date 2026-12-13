# IPR-01-R1 — Scientific methodology remediation (F1–F4)

## Prerequisite

Reviewed repository commit: `9395445daed6a7f2cad2db6e267cceaac202e9df`

IPR-01 verdict: **FAIL — REMEDIATION REQUIRED.**

External remediation design review accepts the proposed scientific amendments in principle, subject to specified modifications (`reviews/IPR-01-DESIGN.md`).

## Objective

Documentation and specification only. Address F1–F4 and associated future instrumentation requirements. Preserve external reviews. Keep IPR-01 formally uncleared. Do not implement IPR-01-R2, IPR-01-R3, or T005.

Budget: **$0**.

## Deliverables

| Deliverable | Path / action |
| --- | --- |
| Revised IPR-01 report (Section A verbatim) + Section B | `reviews/IPR-01.md` |
| Remediation design review (verbatim) | `reviews/IPR-01-DESIGN.md` |
| Research-lead responses | `reviews/IPR-01-RESPONSE.md`; Section B of `reviews/IPR-01.md` |
| Causal estimand / measurement specification | `docs/CAUSAL_ESTIMAND_SPEC.md` |
| Protocol amendments (F1–F4) | `RESEARCH_PROTOCOL.md` |
| This task record | `tasks/IPR-01-R1.md` |
| Status / log updates | `README.md`, `ROADMAP.md`, `CHANGELOG.md`, research log, `data/DATASET_SPEC.md` (status consistency) |
| T002-A / T004 approval status corrections | Protocol header and cross-document status tables |

## Restrictions

- No model downloads, dataset preparation, Modal execution, or experiments.
- Do not implement IPR-01-R2, IPR-01-R3, or T005.
- Do not change budget infrastructure.
- Do not modify the primary research question or introduce additional scientific assumptions beyond the authorized instruction.
- Do not mark IPR-01 cleared.

## F1–F4 remediation mapping and measurable acceptance criteria

### F1 — Routing specificity

| Item | Requirement | Acceptance evidence |
| --- | --- | --- |
| Specificity vs generic sensitivity | Protocol distinguishes generic causal routing sensitivity from affect-specific effects | `RESEARCH_PROTOCOL.md` §2 H1, §10 |
| Required comparisons | Isotropic random; covariance-shaped random from discovery activations; non-affective semantic; discriminant affective | §8; `docs/CAUSAL_ESTIMAND_SPEC.md` §F1 |
| Primary / secondary scaling | Equal L2 at site (primary); natural projection SD (secondary) | §8; estimand spec |
| Natural variation site | Same layer, token policy, iteration as intervention | §8; estimand spec |
| Strength grid | Provisional ±0.5, ±1, ±2 natural SD + zero | Estimand spec (provisional) |
| Natural-range bound | 1st–99th percentile; whole strength levels; freeze violation rate; preserve ± pairs | §8–9; estimand spec |
| Ensemble size | 32 planning target; consider 100 for H1-only after pilot; no per-prompt tail claims from 32 | Estimand spec |
| Primary / secondary metrics | TVD (primary); identities, flips, logits, margins (secondary) | §9 |
| Natural correspondence | Topic-matched natural contrasts; signed shift comparison; controls vs same target; held-out topic generalization; no test-based selection | §2, §8–10; estimand spec |
| Router-alignment controls | Secondary geometric analysis only | §8 |
| Evidence beyond magnitude | Required for affect-specific claims | §2, §10 |

**Measurable acceptance (documentation):** §2 and §10 state a control-relative H1 rule; number of random draws and strength grid are written; natural correspondence is required; finalized vs provisional labels are explicit.

### F2 — Recurrent state and input reinjection

| Item | Requirement | Acceptance evidence |
| --- | --- | --- |
| Primary site | End of recurrent core, before next input injection | §7; estimand spec |
| Huginn mapping | Reported layer 19 (0-based); verify in T006 | §7, §12; estimand spec |
| Iteration selection | Validation; ≥2 subsequent iterations | §7 |
| Single-shot / identical input | Required across A–D | §7 |
| Measurement window | Early recurrent-core layers of next iteration; provisional first three; verify T006 | §7 |
| Records | Pre-injection state; diagonal retention; injected contribution; post-injection state; later routers/trajectories | §6 |
| Retention diagnostic | ‖Dδ‖/‖δ‖; not a nonlinear predictor | §9 |
| Input-dependence diagnostics | Direction in injected-contribution space; neutral-discovery mean replacement; norm-matched random ablations; KL/loss; residual decodability; LEACE if needed | §8; estimand spec |
| Ablation interpretation | Bottom-up dependence, not spontaneous feedback | §8 |
| Injection checkpoint pair | Later replication option | §8 |

**Measurable acceptance (documentation):** Protocol states site, B−C mediation framing for feedback, injection diagnostics, and T006/T007 recording requirements.

### F3 — Controlled causal contrasts

| Item | Requirement | Acceptance evidence |
| --- | --- | --- |
| Conditions | A–D retained | §7 |
| Estimands | B−A, C−A, B−C, D−A, (B−C)−(D−A); controlled, not automatic natural mediation | §7 |
| H2 rule | Both B−C and D−A vs matched controls; replay reproduces relevant aspects | §2, §10 |
| Outcomes | State divergence; next-token KL; signed readout trajectories (H3) | §9 |
| Clamp modes | Indices+weights primary; indices-only secondary | §7 |
| Coverage | Record coverage; provisional 80% threshold | §7 |
| MoE consistency | Recompute `tokens_per_expert` | §6–7 |
| Inference scale | Difference-scale primary; ratios only if denominator separated from zero | §9 |
| Identity checks | Clamp-to-self; replay-to-self | §7 |
| Positive control | Known router-logit intervention; detect before scientific nulls | §7; T008 requirement |

**Measurable acceptance (documentation):** Estimands, primary clamp mode/scope principles, H2 decision rule, coverage threshold, positive control, and identity checks are stated.

### F4 — Falsifiability and feedback direction

| Item | Requirement | Acceptance evidence |
| --- | --- | --- |
| Independent probe | Discovery-trained; distinct from intervention-direction estimation | §5 |
| M(k), odd/even | Defined; odd for direction; even not classified as reinforce/suppress | §2, §9–10 |
| Control-relative H3 | Same target readout for affect vs matched controls | §2, §10 |
| Test order | Two-sided control-relative first; then directional classification | §2 |
| Stabilization | Separate secondary hypothesis; window/thresholds before confirmatory | §2, §12 |
| Equivalence | Provisional 0.1–0.2 natural readout SD; finalize on validation | §9 |
| Outcomes | Supported / contradicted / inconclusive | §10 |
| Nonsignificance | Not evidence of absence alone | §10 |
| Rep. validation failure | Feasibility limitation | §5, §10 |

**Measurable acceptance (documentation):** H3 is directional via odd component; §10 lists outcomes against H3; equivalence and secondary stabilization are marked provisional pending lock.

## Associated requirements for later tasks (not authorized here)

| Task | Binding requirements recorded |
| --- | --- |
| T006 | Verify layer-19 / end-of-core mapping; routers with cross-iteration input; confirm measurement window; injection operator parameters |
| T007 | Record injection/state fields; clamp/replay with `tokens_per_expert`; coverage; identity checks |
| T008 | Hooked=unhooked check; router-logit positive control through B−C and D−A |
| T011 | Independent probe; natural-range stats; no test-based selection |
| T012 | Secondary router-alignment analyses; natural routing contrasts |
| T013 | Single-shot interventions; ensembles; scaling; TVD; natural correspondence |
| T014 | Next-iteration early-core routing; H3 readout trajectories |
| T015 | Condition C; coverage; input-contribution ablation diagnostics |
| T016 | Condition D; identity checks; relevant replay reproduction |
| T017 | Pilot variance; tagged confirmatory lock; apply H1/H2/H3 rules |

## Status consistency corrections (F10 partial)

| Item | Correction |
| --- | --- |
| T002-A | Marked approved at `12eeeed134fd3b6981ff33441d693acc3e198450` in protocol header (aligned with ROADMAP / task file) |
| T004 | Specification approved at foundation review commit `9395445daed6a7f2cad2db6e267cceaac202e9df`; F5 amendments remain for R2 |

## Gate status

**IPR-01 NOT CLEARED.** F5 and F6 remain open Major findings. F1–F4 documentation amendments are implemented pending independent verification.

## Status

Implemented (documentation only); pending research-lead audit of IPR-01-R1.
