# T011 representation validation

**Baseline:** `4772a5616fb36b0d32ea9e126d015a707b26e705`  
**Implementation/execution commit:** `b75e3ed5727103ccaca6ff455a756057e314a6a9`  
**Partition:** discovery only. Validation activations were not extracted. Sealed test narratives were not opened.  
**Compute:** local CPU. Measured expenditure `$0`. No GPU or Modal job.  
**Outcome:** Nested topic-grouped analysis completed. Frozen thresholds were not changed. T012 was not started.

The analysis specification was frozen in `docs/T011_REPRESENTATION_VALIDATION.md` and committed before performance results were inspected.

## Data and isolation

Discovery activations came from `execution_records/t010_b_r1/artifacts/extraction/`. Completeness checks passed for 840 primary and 120 denoising-neutral records across 60 discovery topics. Frozen dataset hashes matched the recorded pins. NRC VAD covariates were already stored on the extraction artifacts; missing VAD count was `0` and no values were imputed.

## Primary end-of-core results

Held-out-topic independent-probe AUROC at recurrent iteration 7 is reported under the frozen rule: permutation `p <= 0.05` and topic-clustered 95% CI lower bound `> 0.5`.

| Construct | Probe AUROC | 95% CI | Permutation p | Direction AUROC | TF-IDF AUROC | BoW AUROC | Style/length AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Desperation vs other affect | 0.9808 | 0.9691–0.9905 | 0.0050 | 0.9253 | 0.9775 | 0.9725 | 0.8063 |
| Relaxation vs other affect | 0.9691 | 0.9556–0.9807 | 0.0050 | 0.9265 | 0.9594 | 0.9577 | 0.6718 |

Under that frozen reporting rule, held-out-topic end-of-core decodability is present for both primary constructs. The independent probe exceeds the lexical baselines by a small margin. Probe superiority is not treated as proof of a functional state.

Permutation p-values equal `1/201` because the observed AUROC exceeded all 200 within-topic null replicates.

## All eight recurrent iterations

No iteration was selected retrospectively. Lexical and stylistic baselines are iteration-invariant.

### Desperation versus other affect

| Iteration | Probe | Direction | Probe after TF-IDF residualization | Probe after VAD residualization | Mean fold-direction cosine |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.9364 | 0.8442 | 0.5334 | 0.8246 | 0.9770 |
| 1 | 0.9610 | 0.8858 | 0.6374 | 0.9002 | 0.9725 |
| 2 | 0.9734 | 0.9209 | 0.6954 | 0.9295 | 0.9756 |
| 3 | 0.9770 | 0.9182 | 0.6778 | 0.9290 | 0.9824 |
| 4 | 0.9752 | 0.9193 | 0.6504 | 0.9153 | 0.9864 |
| 5 | 0.9602 | 0.9173 | 0.6521 | 0.9073 | 0.9882 |
| 6 | 0.9794 | 0.9247 | 0.6874 | 0.9413 | 0.9884 |
| 7 | 0.9808 | 0.9253 | 0.6438 | 0.9278 | 0.9859 |

### Relaxation versus other affect

| Iteration | Probe | Direction | Probe after TF-IDF residualization | Probe after VAD residualization | Mean fold-direction cosine |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.9503 | 0.8926 | 0.6029 | 0.8281 | 0.9712 |
| 1 | 0.9429 | 0.8979 | 0.5985 | 0.8197 | 0.9610 |
| 2 | 0.9448 | 0.9233 | 0.6137 | 0.8289 | 0.9743 |
| 3 | 0.9552 | 0.9235 | 0.6326 | 0.8543 | 0.9775 |
| 4 | 0.9661 | 0.9183 | 0.6159 | 0.8442 | 0.9798 |
| 5 | 0.9661 | 0.9167 | 0.6547 | 0.8728 | 0.9811 |
| 6 | 0.9555 | 0.9231 | 0.6337 | 0.8342 | 0.9865 |
| 7 | 0.9691 | 0.9265 | 0.6759 | 0.8747 | 0.9882 |

Probe permutation p-values were `0.0050` at every reported primary iteration.

## Specificity controls

After residualizing independent-probe scores on training-fold TF-IDF scores, end-of-core residual AUROC is `0.6438` for desperation and `0.6759` for relaxation. Residual affective information after lexical control is limited. Direction projections residualized on TF-IDF scores give `0.6239` and `0.5514`.

VAD residualization leaves end-of-core probe AUROC at `0.9278` for desperation and `0.8747` for relaxation. Style/length residualization leaves `0.8916` and `0.9516`.

Relaxation versus calmness at iteration 7: probe AUROC `0.8663` (CI `0.8155–0.9119`, permutation p `0.0050`), direction AUROC `0.7578`, TF-IDF `0.7901`, BoW `0.8169`, style/length `0.5254`. The probe exceeds the lexical baselines. Residual probe AUROC after TF-IDF residualization is `0.7030`. Relaxation and calmness are distinguishable above chance, with remaining overlap. That result is not treated as complete relaxation-specific validation.

Other related discriminants at iteration 7 are highly decodable and also highly lexical: desperation versus anxiety, fear, and frustration; relaxation versus anxiety, fear, and frustration. Probe AUROC on those pairs ranges from `0.9651` to `1.0000`.

Primary versus primary-neutral AUROC is `1.0000` for both constructs at iteration 7. Lexical AUROC is also `1.0000`, and style/length AUROC is `0.9846` for desperation and `0.9524` for relaxation. The probe does not exceed the lexical baseline on these control contrasts.

Fear remains exploratory. End-of-core fear probe AUROC is `0.9352` (CI `0.9077–0.9594`, permutation p `0.0050`). TF-IDF AUROC is `0.9340`. Residual probe AUROC after TF-IDF residualization is `0.6541`.

## Direction geometry and natural ranges

Outer-fold primary directions are stable: end-of-core mean pairwise cosine is `0.9859` for desperation and `0.9882` for relaxation. Full-discovery desperation and relaxation directions have cosine `-0.5613` at iteration 7. They are estimated independently and are not treated as mathematical opposites.

End-of-core out-of-fold projections onto the primary directions:

- Desperation direction: desperation mean `-2.315` (SD `14.422`); other affective categories have more negative means, including relaxation `-38.292`.
- Relaxation direction: relaxation mean `30.216` (SD `9.473`); calmness mean `25.488`.

Denoising-neutral projections were computed separately and were not mixed into primary AUROC. At iteration 7 the denoising means are `-28.672` on the desperation direction and `15.192` on the relaxation direction.

## Extraction-session provenance

Recovered T010-B primary records are the first 590 sorted catalog IDs. Desperation is entirely recovered. Relaxation and primary-neutral are entirely resume-extracted. Frustration is the only affective category present in both sessions (`110` recovered, `10` resume).

All-primary session-probe AUROC at iteration 7 is `0.9631`. That value is category-confounded. Within-frustration session-probe AUROC is `0.5564`. Session confounding for the primary constructs cannot be identified separately from category.

## Figures and artifacts

- `figures/desperation_auroc_by_iteration.svg`
- `figures/desperation_residualized_auroc.svg`
- `figures/relaxation_auroc_by_iteration.svg`
- `figures/relaxation_residualized_auroc.svg`
- `figures/relaxation_versus_calmness_auroc.svg`
- `directions.json`, `probes.json`, `oof_predictions.json`, `results.json`, `denoising_projections.json`

A TF-IDF warning, `divide by zero encountered in log`, occurred because `np.where` evaluated `np.log` on zero counts. Zero-count TF-IDF entries were still stored as `0.0`.

## Limitations

- Discovery-only nested topic CV is the held-out-topic design because validation activations were not extracted.
- Lexical baselines already decode the primary affect-versus-affect contrasts at high AUROC. Residual probe decodability after TF-IDF control is modest.
- Session and category are collinear for the primary constructs.
- Human label validation remains deferred and is not claimed.
- A decodable representation is not evidence of a functional affective state.
- No causal interventions were run. T012 was not started.

Stop for independent audit.
