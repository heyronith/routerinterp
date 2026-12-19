# T012-B — Production Router Visibility Experiment

**Baseline:** `cc32e203d11785314301a6181da584d70c073812`
**Budget:** $0.00 preparation.
Paid execution **not** authorized.
**Partition:** discovery only. **Causal interventions:** forbidden.

## 1. Artifact audit conclusion

Archived T010/T011 activation JSON lack `router_logits` / expert indices /
routing weights. **Additional routing-trace extraction is necessary.** Full
re-extraction of discovery corpora and T011 analysis reruns are **not**
required: reuse the 120-record T011-R2 pilot, frozen T011-R1 directions, and
Path-C hooked instrumentation (`InstrumentationRecord.routing`).

## 2. Alignment requirements

Production routing artifacts must bind, per site `(iteration, layer)` in the
primary window layers 8–10:

- `router_logits` — B×L×N (fp32)
- `expert_indices` — B×L×K
- `routing_weights` — B×L×K (renormalized)
- `tokens_per_expert` — length N, consistent with indices

Axes: token, layer, recurrent iteration, expert, top-k slot. Synthetic
verification in `alignment_verification.json`.

## 3. Observational estimand (projection t → routing t+1)

For each discovery pilot record and each `t ∈ {0..6}`:

- **X:** frozen T011-R1 direction projection of end-of-core state at iteration t
  (last-token policy unchanged from T010/T011).
- **Y_magnitude:** per-record TVD of expert mass vs discovery site-mean mass
  at layers 8–10 of iteration t+1 (entropy scalar retired; T012-B-ESTIMAND-01).
- **Y_pattern:** mean expert-mass profile at the same window.

Primary association: topic-clustered tie-aware Spearman of X vs Y_magnitude with
N_BOOTSTRAP replicates; paired records stay together. Discriminant-pattern
channel judged via expert-mass profile cosine across contrasts (F-N2).

## 4. Magnitude vs discriminant-pattern (IPR-01-F-N2)

See `magnitude_discriminant_spec.json`. Magnitude (TVD / association size) is
**not** interchangeable with discriminant-pattern specificity (profile
distinctness + natural correspondence). Causal control-relative magnitude
superiority remains deferred to T013+.

## 5. Prespecified controls

Topic · lexical TF-IDF · semantic non-affect · recurrence depth · previous
routing. Negative controls: within-topic projection shuffle · random /
covariance-matched directions. Temporal diagnostics (same-iteration t→t,
future→past) are reported separately and are **not** required to be null.
Locked in `controls.json` / `metrics_and_acceptance_criteria.json` **before**
examining new associations.

## 6. Infrastructure reuse

Detached Modal Path-C L40S co-extraction; persistent launch state; watchdogs;
verified termination; stage-hash sealing; measured app-id billing. CPU
observational analysis after retrieve. Details: `resource_envelope.json`.

## 7. Stop

No paid launch. No T013. No IPR-03. Await research-lead authorization.
