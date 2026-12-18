# IER-01-R1-N1 — Projection estimand clarification (T011-R2-C)

**Attributed to:** research-lead authorized task T011-R2-C  
**Threshold:** unchanged at 0.90  
**Frozen aggregation rules:** preserved (topic-clustered bootstrap; paired records stay together)

## Clarification

The projection gate estimates the **global** tie-aware Spearman correlation of
paired projections across all matched contrast records **per iteration**, then
aggregates by the **median across the eight iterations**.

Uncertainty uses **topic-clustered resampling**: each bootstrap replicate
resamples complete topic clusters, keeps paired records together, and
**recomputes** the same median-of-iterations statistic (default 2,000 replicates).

## Removed

- Within-topic Spearman pooling as the gated statistic
- Artificial fallback that replicated the global value once per topic (zero-width CIs)

## Verification

Synthetic controls only (`projection_estimand_post_fix.json`, unit tests).
Genuine activations are not analyzed in this task.
