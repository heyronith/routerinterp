# T013–T016 — Exploratory causal pilot implementation

**Status:** Final launch preparation pending audit. Scientific execution unexecuted.  
**Baseline:** `76e3d62cb28d58294d55d2823162ca24b171c97e`  
**Launch preparation:** `docs/IPR-03-A_LAUNCH_PREPARATION.md`
**Paid execution:** unauthorized. `$4` is a planning ceiling only.

This package implements the independently reviewed IPR-03-A pilot under conditions C1–C6. It does not launch GPU work, open the sealed test partition, relaunch the suspended positive-control pathway, or make confirmatory claims.

## Scientific locks

- Sample: 24 desperation validation prompts, 12 topics, membership SHA-256 `0544111f…`, record-id SHA-256 `2d2d87e6…`.
- Directions: 25 total, both signs, locked dose `10.559744773938808`.
- Intervention: end-of-core carried state, iteration 0, last story token, before input reinjection.
- Clamp and replay: all recurrent-core MoE layers on post-intervention iterations, `indices_and_weights`.
- Primary H1 measurement: next-iteration layers 8–10, all 25 experts.
- Primary H2/H3 readout: end-of-core iteration 2, last story token, discovery-fitted T011 probe.
- H2 primary contrasts: B−C and D−A relative to matched controls. C−A is secondary.
- Replay: mechanical integrity (`C` routing equals `A`; `D` routing equals `B`) is distinct from scientific correspondence of D−A onto B−A.
- H3: `M(k)=B(k)−C(k)`; odd `[M(+k)−M(−k)]/2`; even sign-independent; control-relative feedback.

The research-lead implementation lock clamps and replays the full recurrent core. Layers 8–10 remain the primary H1 routing measurement window.

## Execution pathway

1. Compute and authenticate condition A once per prompt.
2. Recapture A and require cached-baseline equivalence.
3. Run clamp-to-self and replay-to-self identities.
4. Check all 50 signed perturbations from the cached A state, including realized-norm matching at 5% tolerance.
5. Reuse cached A routing and state for B–D.
6. Stop analysis if fidelity, identity, packaging or provenance fails.

The 50 signed checks are CPU BF16 evaluations of the cached carried state. They add no GPU forwards.

## Statistics

- Primary uncertainty: topic-level Student-t intervals after within-topic averaging.
- Bootstrap intervals: sensitivity only, 2,000 resamples, seed `20261225`.
- Report each control-draw contrast, family range and draw-level uncertainty.
- No confirmatory significance or tail-rank claims.
- If the isotropic-family mean routing TVD is below `0.02`, classify routing nulls as instrument-insensitive.

## Cost

Itemized forwards: 24 prompts × (A + cached-A recapture + clamp-to-self + replay-to-self + 25 × 2 × B/C/D) = 3,696. Six invocations of four prompts. Proposed timeout 1,800 s. See `execution_records/ipr_03_a/cost_estimate.json`.

## Record corrections

Historical prospective FAIL numerical and relative-dose FAIL integrity remain permanent. The independent reviewer approved a conditional recovery; research leadership subsequently suspended it. Distinctness uses activation-space `coef / scale`. Natural-contrast file SHA-256 `9f3c41f6…` and content SHA-256 `b321ae41…` are discovery-only references with matching attrition disclosed. Dose `10.5597` is 1.0× all-category discovery SD and about 0.74× desperation-only discovery SD. Claims are restricted to the sampled desperation prompts.

## Stop

Stop for research-lead implementation audit and explicit owner expenditure authorization.
