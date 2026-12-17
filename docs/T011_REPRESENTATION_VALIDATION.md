# T011 representation validation

**Status:** analysis specification frozen before inspecting performance results. Results are archived in `execution_records/t011/`.  
**Baseline:** `4772a5616fb36b0d32ea9e126d015a707b26e705`  
**Partition:** discovery only. Validation activations were not extracted. Sealed test narratives are not opened.

This note freezes operational choices that implement already authorized T011 requirements. It does not add confirmatory claims, change dataset hashes, or authorize T012.

## Constructs

- Primary intervention-direction and readout targets: desperation and relaxation, estimated independently.
- Fear remains exploratory.
- Calmness is the same-quadrant discriminant for relaxation.
- Related affective discriminants: anxiety, frustration, fear, and calmness.
- Primary-neutral narratives are an evaluation-control contrast.
- Denoising neutrals are analyzed separately and are not mixed into primary evaluation AUROC.

Desperation and relaxation are not treated as mathematical opposites. If relaxation cannot be distinguished from calmness, later claims narrow to the validated broader construct. That outcome is not relaxation-specific validation.

## Representation site

Last non-truncated token, physical layer 19, end-of-core carried state before input reinjection, all eight recurrent iterations. Every iteration is reported. No iteration is selected retrospectively. The end-of-core feasibility report uses recurrent iteration 7.

## Nested cross-validation

- Outer evaluation: 5 topic-grouped folds over the 60 discovery topics.
- Inner hyperparameter selection: 4 topic-grouped folds on the outer training topics.
- All standardization, vocabulary fitting, direction estimation, residualization, and logistic `C` selection occur inside training folds.
- Seed: `20261216`.

Topic identity cannot transfer to held-out topics. That grouping is the topic control.

## Methods

Intervention-direction estimation uses the unit-normalized difference of class means. Primary directions use affect-versus-affect contrasts: the target category versus the other five affective primary categories.

The independent readout probe is L2-regularized logistic regression, which is distinct from difference-of-means direction estimation. Candidate `C` values `{0.01, 0.1, 1.0, 10.0}` are selected by inner-fold AUROC. Class weights are balanced.

Lexical baselines are discovery-fold bag-of-words and TF-IDF features with the same logistic probe. Bag-of-words uses binary term presence. TF-IDF uses smoothed document frequency, log term frequency, and L2 normalization. These narrative features do not depend on recurrent iteration. They are fitted once per contrast under nested topic folds and reported beside every iteration's activation metrics.

Stylistic and length confounds use a logistic baseline on word count, token count, character count, perspective, and dialogue flags. That baseline is likewise iteration-invariant.

NRC VAD residualization is ordinary least squares with intercept on narrative valence, arousal, dominance, and coverage, fitted on training-fold discovery rows only, using `residualize_discovery_only`. Affective direction projections and independent-probe scores are residualized on those VAD covariates, on training-fold TF-IDF probe scores, and on stylistic/length covariates. Missing VAD values are reported and not imputed.

## Inference

Out-of-fold AUROC is the primary decodability metric. Uncertainty uses 2,000 topic-clustered bootstrap resamples. Label-permutation controls use 200 within-topic category permutations and a one-sided p-value. Probe permutations hold logistic `C` at the modal inner-selected value from the unpermuted nested analysis. These reporting conventions are frozen at `alpha = 0.05`. Thresholds are not changed after inspecting results.

Natural projection ranges report discovery percentiles and standard deviations. Direction stability reports cosine similarity among outer-fold directions.

## Extraction-session provenance

T010-B recovered primary records are the first 590 sorted discovery catalog IDs. Remaining primary records and all denoising neutrals were extracted in T010-B-R1.

That recovered prefix is category-collinear: desperation is entirely recovered; relaxation and primary-neutral are entirely resume-extracted; frustration is the only affective category present in both sessions. Session-probe AUROC on all primary records is therefore confounded with category. Within-frustration session decoding is reported as the only within-category session comparison. Session confounding for the primary constructs cannot be identified separately from category.

## Feasibility reporting

Held-out-topic end-of-core decodability is described from the frozen permutation and interval rules above. Probe superiority over lexical baselines is reported and is not treated as proof of a functional state. Specificity against lexical, stylistic, VAD, and discriminant controls is reported without adding new gates after results. Negative findings are reported without modifying thresholds.

## Out of scope

No sealed-test access. No causal interventions. No T012. No dataset expansion for a wider valence–arousal sample. Human label validation remains deferred and is not claimed.
