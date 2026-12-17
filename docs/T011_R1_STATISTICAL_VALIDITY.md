# T011-R1 statistical validity correction

**Status:** correction specification frozen before inspecting corrected performance results.  
**Baseline:** `66a9795b9fdcc84a4728fac8dda778bbaa40832a`  
**Original T011 archive:** `execution_records/t011/` is preserved unchanged.

This note freezes operational corrections required by T011-R1. Constructs, iteration reporting, and significance thresholds remain those frozen for T011. No T012, sealed-test access, or causal interventions.

## Priority

Corrected computation is required first for:

- desperation versus the other five affective categories
- relaxation versus the other five affective categories
- relaxation versus calmness

Other original T011 analyses are preserved and marked `awaiting_corrected_computation`. They are not recomputed in this correction.

## Nested topic folds

Outer evaluation uses 5 topic-grouped folds. Inner hyperparameter selection uses 4 topic-grouped folds on the current training topics. The outer-fold seed is `20261216` for every model of a priority contrast, including every recurrent iteration. Observed and permutation statistics use those same outer folds.

Paired lexical-versus-activation comparisons use the same outer folds, so probe and lexical out-of-fold scores refer to the same held-out topics.

## Preprocessing scope

Vocabulary, IDF, and standardization are fitted independently inside every relevant training fold. Inner hyperparameter folds do not reuse an outer-training vocabulary, IDF, or standardization fitted with inner held-out topics.

## Hyperparameter selection

Logistic `C` is selected by inner-fold AUROC on `{0.01, 0.1, 1.0, 10.0}`. Observed and permuted labels use the same nested selection procedure. The original modal-`C` permutation shortcut is not used.

## Cross-fitted residualization

For each outer fold:

1. Nuisance models and the readout model are fitted without the outer held-out topics.
2. Logistic `C` for residualization cross-fit models is selected on the outer training topics only.
3. Within the outer training topics, scores used to fit residualization coefficients are cross-fitted, so a training row is scored by a model that did not train on that row's topic.
4. Residualization ordinary least squares is fitted only on those outer-training cross-fitted scores and covariates.
5. Outer held-out scores are residualized with those coefficients.

Nuisance covariates are NRC VAD values, stylistic/length covariates, and training-fold TF-IDF probe scores. Missing VAD values are reported and not imputed.

## Inference

Out-of-fold AUROC remains the primary decodability metric. Uncertainty uses 2,000 topic-clustered bootstrap resamples. Label-permutation controls use 200 within-topic permutations and a one-sided p-value. Paired topic-clustered 95% intervals are reported for AUROC differences between the independent probe and each lexical baseline. Reporting remains `alpha = 0.05` and chance AUROC `0.5`. Thresholds are not changed after inspecting results.

## Solver and full-discovery probes

The L2 logistic IRLS solver records iteration count, final step size, and convergence. Any optimized solver path must match the reference IRLS implementation within absolute tolerance `1e-8` on frozen synthetic checks before corrected analysis proceeds.

Independently fitted full-discovery readout probes are exported for later use. Their `C` is selected by discovery-only inner topic CV. These full-discovery probes are not used as the held-out evaluation scores.

## Runtime controls

Corrected execution uses deterministic parallel permutation, intermediate checkpoints, progress counters, and runtime profiling. Worker count does not change the statistical result.

## Out of scope

Original T011 files are not overwritten. No sealed-test access. No causal interventions. No T012.
