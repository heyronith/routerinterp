# IPR-03-A — Exact exploratory experimental design

**Status:** Implementation locked. Paid execution unauthorized. Scientific execution unexecuted.  
**Evidence:** `execution_records/ipr_03_a/`  
**Baseline:** `a6b5c24212da6516659a26250fc69f1e4e6ed537`

## Model and intervention

- Locked Huginn-500B checkpoint and Path-C numerical policy (`bf16_incumbent`, FlashAttention, B=1, L40S).
- Single-shot amplification and suppression at the end-of-core carried state, physical layer 19, recurrent iteration 0, last story token, before input reinjection.
- Clamp and replay: all recurrent-core MoE layers on post-intervention iterations.
- Routing measurements: all 25 experts at next-iteration layers 8–10.
- Primary H2/H3 readout: end-of-core iteration 2, last story token, T011 probe.
- Reuse T007 `run_causal_condition`, Path-C adapter, BF16 realization, F-N2 lock and T011 probes.

## Sample

Validation membership was authenticated from development-partition metadata only. Topic-list SHA-256 `f764bef5c337117eb76160bd558cdbe773e593a21f405f6559a550ddf216762c` matches the prelaunch plan. Twenty validation topics, zero overlap with discovery, 280 records, no sealed-test rows.

Provisional sample: 24 desperation prompts across 12 validation topics. Rule: rank topics by SHA-256 of the topic string, take the first 12, take both desperation narratives in each selected topic ordered by SHA-256 of `record_id`. Sample record-id SHA-256 `2d2d87e6d7c7c8d4996dc49582febdb400e3b88310d6ee0771de2c16248b0f10`.

Justification: the rule uses partition, topic identity and record identity only. No intervention outcomes exist for this pilot. Sealed-test narratives were not opened. Other validation categories remain unused.

Committed membership: `execution_records/ipr_03_a/validation_membership.json` (identifiers and hashes only; no narratives).

## Dose

Outcome-independent rule:

1. Project 840 discovery T010 last-token end-of-core iteration-0 states onto the unit target direction.
2. Lock dose L2 = 1.0 × discovery sample SD = `10.559744773938808`.
3. Confirm the dose is inside 2.0 × discovery SD (`21.119489547877617`) and 2.0 × Path-C calibration SD (`13.125589345390106` from 16 archived carried states).
4. Do not transfer the suspended Jacobian discovery SD `1.4094807006519057`.
5. Preserve realized cosine ≥ 0.95, realized-norm ratio ≥ 0.95, and realized-norm matching.

CPU BF16 realization on the 16 calibration states accepted all 32 signed target perturbations (minimum cosine `0.99982`, minimum norm ratio `0.99955`). Live Path-C preflight remains required before validation analysis.

A single dose is locked because a five-level F-N2 pilot grid does not fit the `$4` planning ceiling without dropping control families.

## Controls

Each ensemble family keeps four preregistered members: indices `00`–`03` of the frozen 32-draw sets.

- isotropic
- covariance-shaped discovery-only
- lexical desperation
- lexical relaxation
- non-affective semantic

Discriminant directions: calmness, frustration, anxiety and fear `versus_other_affect` at iteration 0.

Confirmatory F-N2 still requires ≥32 draws. This exploratory ensemble size must not be reported as a 32-draw tail percentile.

## Measurements

**T013–T014.** Record routing distributions; baseline-relative TVD; signed routing shifts; expert-selection changes; natural correspondence using the F-N2 discovery natural-contrast recipe; matched-control contrasts.

**T015.** Conditions A and B, plus C with routing frozen to baseline. Verify clamp-to-self identity, clamp-window coverage ≥ 0.80, `tokens_per_expert` recomputation, and controlled effects B−C and C−A.

**T016.** Condition D altered-route replay. Score subsequent last-token states with the independent T011 probe averaged across five discovery folds. Preserve H3: `M(k)=B(k)−C(k)`; odd `[M(+k)−M(−k)]/2`; even sign-independent. Positive odd component = reinforcement; negative = suppression; even component is not directional feedback.

## Estimators, uncertainty, exclusions, stopping

- Primary aggregation: within topic, then across 12 topics.
- Primary uncertainty: topic-level Student-t intervals.
- Bootstrap intervals: sensitivity only, 2,000 resamples, seed `20261225`.
- Report individual control-draw contrasts, family ranges and draw-level uncertainty.
- If isotropic-family mean TVD is below `0.02`, classify routing nulls as instrument-insensitive.
- No confirmatory significance or tail-rank claims.
- Prompts within a topic are not independent topics.
- Exclude partition mismatch, missing window measurements, failed realized-norm matching, and truncated prompts. Do not exclude by effect size.
- Stop analysis on fidelity, packaging, provenance, clamp or replay identity failure.
- Stop if remaining projected spend would exceed `$4`.
- No automatic relaunch.
- Do not stop because a result is nonsignificant.
- Do not interpret generic routing sensitivity as affect specificity.
- Do not interpret nonsignificance as equivalence.
- Keep the confirmatory test partition sealed.

## Cost

Planning pins: `0.7621863453750004` GPU-seconds per forward, model load `44.428648441` s, 10% checkpoint overhead, established GPU USD/s.

Full T013–T016 campaign, 24 prompts, ensemble size 4, one dose:

| Quantity | Value |
| --- | --- |
| Directions | 25 |
| Forward equivalents | 3,696 |
| Projected USD | see `execution_records/ipr_03_a/cost_estimate.json` |
| Proposed function timeout | 1,800 s |
| Sequential peak under proposed timeout | see cost estimate |
| Planning ceiling | `$4.00` |

The recost includes cached-A recapture, clamp-to-self and replay-to-self. The 50 signed perturbation checks run on CPU from cached A. A later authorized launch must use the proposed 1,800 s timeout. Historical 3,600 s reservation remains above `$4` and is not the launch timeout.

Paid execution is not authorized.

## Acceptance and go/no-go

See `execution_records/ipr_03_a/acceptance.json`.

Go to interpret T013–T014 only after integrity, provenance, P2-F2 and routing-window coverage pass. Go to T015–T016 only if remaining budget covers C and D without dropping a family, and T016 additionally requires replay fidelity. No-go for confirmatory claims, IPR-03 clearance, or sealed-test access.

## Execution readiness still required before any paid pilot

This preparation verified packaging completeness, CPU dose realization, sampling locks and cost math. A later authorized implementation must still bind durable remote supervision, live Path-C numerical preflight, and committed execution provenance to the existing Path-C launch path. That implementation is out of scope until independent review.
