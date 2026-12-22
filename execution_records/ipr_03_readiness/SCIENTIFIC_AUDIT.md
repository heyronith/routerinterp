# IPR-03 scientific representation audit: F1 and F2

Source: sealed IPR-03-R5.9 scientific output, invocation `IPR-03-R5_9-production-1`, execution SHA `60e526d017a2975f445800eefdc3c44816a8796d`, evidence commit `72f0056b9c59eb29fc4e29abf8487885d2380edb`.

This audit reads the completed results. It does not recompute any statistical unit. The source contains 105 statistical units: 15 contrasts at iterations 0, 1, 2, 3, 4, 5 and 7. A separate supplement supplies the genuine residualized logistic probe for `fear_versus_other_affect` at iteration 0. All 105 units record `scientific_eligibility: eligible`. The pipeline records 2,000 bootstrap replicates and 200 permutations.

The machine-readable audit is `statistical_unit_audit.json`. It records the SHA-256 of every source result file.

## Original and residualized representation performance

At selected intervention iteration 0:

| Contrast | Probe AUROC | TF-IDF AUROC | Probe − TF-IDF 95% CI | Residualized direction AUROC [95% CI] | Genuine residualized logistic probe [95% CI] |
| --- | ---: | ---: | --- | --- | --- |
| desperation vs other affect | 0.9463 | 0.9709 | [-0.0473, -0.0023] | 0.7109 [0.6418, 0.7746] | 0.7867 [0.7367, 0.8316] |
| relaxation vs other affect | 0.9503 | 0.9510 | [-0.0206, 0.0206] | 0.6021 [0.5412, 0.6626] | 0.6593 [0.5949, 0.7242] |
| relaxation vs calmness | 0.7979 | 0.8055 | [-0.0710, 0.0588] | 0.6047 [0.5367, 0.6749] | 0.6799 [0.6142, 0.7474] |
| desperation vs anxiety | 0.9593 | 0.9603 | [-0.0269, 0.0230] | 0.6913 [0.6237, 0.7522] | 0.7594 [0.6893, 0.8219] |
| desperation vs frustration | 0.9400 | 0.9740 | [-0.0660, -0.0040] | 0.7254 [0.6545, 0.7874] | 0.7778 [0.7170, 0.8340] |
| desperation vs fear | 0.9505 | 0.9776 | [-0.0540, -0.0014] | 0.6358 [0.5674, 0.6989] | 0.6995 [0.6392, 0.7565] |

The original activation probes discriminate categories well. Lexical baselines are similarly high. Across all 105 units, the paired probe-minus-TF-IDF interval has a lower bound above zero in 10 units, and the paired probe-minus-BoW interval has a lower bound above zero in 10 units. Those 10 units are anxiety, calmness and fear against other affect at iterations 4, 5 and 7, plus calmness against other affect at iteration 3. None of the desperation-versus-other-affect or relaxation-versus-other-affect units has a paired interval lower bound above zero against TF-IDF.

At iteration 0, desperation versus other affect has a probe-minus-TF-IDF interval entirely below zero. The activation probe is below the TF-IDF baseline there.

## Lexical baselines and paired confidence intervals

The table at the end reports probe, TF-IDF and bag-of-words AUROC and the paired probe-minus-TF-IDF interval for every unit. Stored `probe_exceeds_tfidf_ci` and `probe_exceeds_bow_ci` flags agree with the rule that the paired lower bound must be above zero for all 105 units.

The primary desperation and relaxation contrasts do not show an activation-probe advantage over lexical baselines. Claim boundaries should retain **“F9 lexical specificity: not met”** for desperation versus other affect, relaxation versus other affect, and relaxation versus calmness. The exact phrase was present in the external review criterion and was not found in the sealed R5.9 scientific JSON outputs. This report records that boundary explicitly.

## Category discriminability

The nine contrasts named by F2 are present at all seven iterations: fear versus other affect; desperation versus anxiety, fear, frustration and primary neutral; and relaxation versus anxiety, frustration, fear and primary neutral. Relaxation versus calmness is also present.

Pairwise category contrasts against neutral approach AUROC 1 for both activation probes and lexical baselines. Those contrasts show that the categories are separable from neutral text. They do not establish separation beyond lexical content.

Length sensitivity is material for some contrasts. At iteration 0, length AUROC is 0.9633 for desperation versus primary neutral and 0.8519 for relaxation versus primary neutral. Length AUROC is 0.7537 for desperation versus other affect. The table includes length AUROC for each unit.

## Permutation significance

Each residualized-direction result uses 200 permutations. At iteration 0, relaxation versus fear has residualized-direction AUROC 0.5856, interval [0.5026, 0.6663], and permutation p = 0.0547. Its stored field `meets_ac12_ci_rule` is true because the interval lower bound exceeds 0.5. The joint AC1.2 rule also requires p ≤ 0.05, so this unit does not meet the joint rule. This contrast is outside the discriminant comparisons named in AC2.3.

The permutation records state `residualizer_cached_across_permutations: true` and `residualizer_refit_each_permute: false`. The residualized-direction records state `nuisance_fit_train_only: true`. Caching the residualizer across permutations is a limitation for interpretation of permutation p-values. This audit does not alter the completed permutation procedure.

Relaxation versus primary neutral does not meet the joint rule at iterations 0–3. At iteration 0 its residualized-direction interval is [0.4778, 0.6500] and p = 0.1095.

## Representation trajectories across recurrent iterations

Residualized-direction AUROC generally increases with recurrent iteration. Examples:

- Desperation versus other affect: 0.7109 at iteration 0 and 0.8169 at iteration 7.
- Relaxation versus other affect: 0.6021 at iteration 0 and 0.7287 at iteration 7.
- Relaxation versus calmness: 0.6047 at iteration 0 and 0.7393 at iteration 7.
- Desperation versus frustration: 0.7254 at iteration 0 and 0.8406 at iteration 7.

The cosine between the residualized direction and the frozen direction varies. For relaxation versus other affect it is 0.3258 at iteration 0. For desperation versus other affect it is 0.7659 at iteration 0. Residualization changes the relaxation direction substantially relative to its frozen direction.

## Session provenance and potential confounding

Session provenance covers 840 discovery records, with 120 records in each of anxiety, calmness, desperation, fear, frustration, neutral and relaxation. All seven categories are assigned to the discovery session. The record marks provenance eligible and includes the warning that T011-R2 validates reproducibility only for categories present in its paired Path-C pilot sample.

The shared discovery provenance does not separate category from session. It also does not remove topic, lexical or length confounding. The sealed test partition was not accessed for this audit.

## Intervention iteration suitability

The pipeline records `selected_iteration: 0`. Candidate intervention iterations are 0 through 5. Iteration 7 is the end of the core.

At iteration 0:

- Desperation versus other affect: residualized direction 0.7109 [0.6418, 0.7746], p = 0.0050.
- Relaxation versus other affect: residualized direction 0.6021 [0.5412, 0.6626], p = 0.0050.
- Desperation versus frustration: 0.7254 [0.6545, 0.7874], p = 0.0050.
- Desperation versus anxiety: 0.6913 [0.6237, 0.7522], p = 0.0050.
- Relaxation versus calmness: 0.6047 [0.5367, 0.6749], p = 0.0050.

These results meet the numerical AC1.2 rule at the selected iteration. AC1.2 says either outcome permits T013, with claim language determined by the rule. Iteration 0 remains the recorded selected intervention iteration. This audit does not select a different iteration.

## Direction and control-ensemble validity

All 105 exported steering arrays equal the steering vectors stored in the corresponding unit results, and the export metadata hashes equal the unit residualized-direction hashes.

The canonical lexical ensembles contain 32 directions each:

- Desperation ensemble SHA-256 `495483314ea54073b70a6e7f618a4e320d2df62f060a707ae8319d3656db10b6`; minimum held-out lexical predictability 0.01752229029795574; median pairwise absolute cosine 0.29863228676820697.
- Relaxation ensemble SHA-256 `e599dc39dc526ee0e46411dafb6d0b0447112936e6d4b3b640f4d749aefba19e`; minimum held-out lexical predictability 0.002554776629014499; median pairwise absolute cosine 0.2711040516606886.

Both minimum held-out predictability values are positive and small. The ensembles satisfy the recorded count requirement of at least 32. Their weak minimum predictability limits how strongly an individual control can be described as lexically predictive.

Direction cosine matrix at the selected iteration:

| | anxiety | calmness | desperation | fear | frustration | relaxation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anxiety | 1.000 | -0.100 | -0.340 | -0.362 | -0.208 | -0.039 |
| calmness | -0.100 | 1.000 | -0.080 | 0.087 | -0.285 | -0.603 |
| desperation | -0.340 | -0.080 | 1.000 | 0.035 | -0.548 | -0.016 |
| fear | -0.362 | 0.087 | 0.035 | 1.000 | -0.329 | -0.080 |
| frustration | -0.208 | -0.285 | -0.548 | -0.329 | 1.000 | 0.021 |
| relaxation | -0.039 | -0.603 | -0.016 | -0.080 | 0.021 | 1.000 |

The secondary target `desperation_orthogonal_to_relaxation` is registered. Its canonical content hash is `951a3106ef14905bd3eef9b1e5d1b44966a2f7c1d07511ff8e83954e3bdb938e`.

## Claim boundaries

The pipeline records:

- `desperation_claim_label`: “desperation (lexically residualized; AC1.2 met vs frustration+anxiety)”
- `relaxation_claim_label`: “relaxation (lexically residualized; AC1.2 met vs calmness)”
- `residualization_alone_does_not_establish_affect_specificity`: true

Under AC2.3, the residualized desperation direction meets the AC1.2 numerical rule against both frustration and anxiety at iteration 0. The residualized relaxation direction meets that rule against calmness at iteration 0. Those comparisons support the labels recorded by the pipeline under the locked narrowing rule.

Residualization alone does not establish affect specificity. The primary activation probes do not exceed the lexical baselines under the paired-interval rule. F9 lexical specificity remains not met. The results support decodable category-associated content and residualized discrimination under the stated rule. They do not establish that an intervention effect would be specific to an affective state rather than lexical or situational content.

The genuine residualized logistic probe is distinct from the residualized-direction projection. The fear-versus-other-affect unit at iteration 0 records its genuine probe as not computed. Its supplement records genuine residualized logistic-probe AUROC 0.7666 [0.7139, 0.8132], method `nested_tfidf_pc_activation_residualized_logistic_probe`, status computed. The original unit file is preserved.

## Acceptance status for F1 and F2

| Criterion | Status | Evidence |
| --- | --- | --- |
| AC1.1 | Satisfied for CI flags; claim-boundary wording recorded in this report | CI flags match paired lower bounds. The phrase “F9 lexical specificity: not met” is recorded here for the three contrasts. |
| AC1.2 | Reporting requirement satisfied; numerical rule met at selected iteration | Desperation and relaxation residualized directions are reported at iterations 0–5, with intervals, 200 permutations and cosine with frozen direction. Permutation residualizer caching is a limitation. |
| AC1.3 | Count requirement satisfied, subject to direction-lock acceptance | Two lexical ensembles of 32 directions are present in the sealed exports. |
| AC1.4 | Pending direction-lock acceptance | The canonical set is proposed and hash-verified. Independent acceptance remains outstanding. No T013 forward pass has been initiated. |
| AC2.1 | Satisfied | All nine named contrasts are present at iterations 0–5 and 7, with probe, lexical baselines, paired intervals, residualized probe and residualized direction. Fear iteration 0 genuine probe is in the supplement. |
| AC2.2 | Directions present, pending direction-lock acceptance | Calmness, frustration, anxiety and fear direction exports are included in the canonical set. |
| AC2.3 | Satisfied under the recorded numerical rule | Pipeline labels apply the narrowing rule using the required discriminant comparisons at iteration 0. |
| AC2.4 | Satisfied, subject to direction-lock acceptance | Cosine matrix is reported and the orthogonal desperation target is registered. |

## All 105 statistical units

Values are rounded to four decimal places. “Joint AC1.2” applies both the interval lower bound above 0.5 and permutation p ≤ 0.05.

| Unit | Probe | TF-IDF | BoW | Probe−TF-IDF 95% CI | Residualized direction AUROC [95% CI] | Permutation p | Joint AC1.2 | Cosine vs frozen | Genuine residualized probe [95% CI] | Length AUROC |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- | ---: | --- | ---: |
| anxiety_versus_other_affect t0 | 0.8751 | 0.8617 | 0.8647 | [-0.0249, 0.0508] | 0.7048 [0.6527, 0.7527] | 0.0050 | yes | 0.7523 | 0.7618 [0.7108, 0.8084] | 0.5387 |
| anxiety_versus_other_affect t1 | 0.8423 | 0.8617 | 0.8647 | [-0.0602, 0.0234] | 0.6747 [0.6153, 0.7322] | 0.0050 | yes | 0.7604 | 0.7194 [0.6686, 0.7664] | 0.5387 |
| anxiety_versus_other_affect t2 | 0.8654 | 0.8617 | 0.8647 | [-0.0344, 0.0431] | 0.6954 [0.6324, 0.7562] | 0.0050 | yes | 0.7834 | 0.7433 [0.6866, 0.7960] | 0.5387 |
| anxiety_versus_other_affect t3 | 0.8974 | 0.8617 | 0.8647 | [-0.0003, 0.0721] | 0.7298 [0.6736, 0.7844] | 0.0050 | yes | 0.7701 | 0.7973 [0.7492, 0.8416] | 0.5387 |
| anxiety_versus_other_affect t4 | 0.9307 | 0.8617 | 0.8647 | [0.0376, 0.1028] | 0.7590 [0.7127, 0.8051] | 0.0050 | yes | 0.7597 | 0.8391 [0.7964, 0.8783] | 0.5387 |
| anxiety_versus_other_affect t5 | 0.9279 | 0.8617 | 0.8647 | [0.0369, 0.0978] | 0.7524 [0.7005, 0.8044] | 0.0050 | yes | 0.7481 | 0.8407 [0.7964, 0.8821] | 0.5387 |
| anxiety_versus_other_affect t7 | 0.9136 | 0.8617 | 0.8647 | [0.0200, 0.0830] | 0.7436 [0.6912, 0.7986] | 0.0050 | yes | 0.7188 | 0.8191 [0.7710, 0.8650] | 0.5387 |
| calmness_versus_other_affect t0 | 0.9334 | 0.9216 | 0.9210 | [-0.0151, 0.0422] | 0.7309 [0.6818, 0.7771] | 0.0050 | yes | 0.6941 | 0.7622 [0.7150, 0.8084] | 0.3555 |
| calmness_versus_other_affect t1 | 0.9313 | 0.9216 | 0.9210 | [-0.0193, 0.0406] | 0.7395 [0.6898, 0.7866] | 0.0050 | yes | 0.7263 | 0.7546 [0.7042, 0.8060] | 0.3555 |
| calmness_versus_other_affect t2 | 0.9406 | 0.9216 | 0.9210 | [-0.0066, 0.0471] | 0.7181 [0.6688, 0.7649] | 0.0050 | yes | 0.6659 | 0.7854 [0.7376, 0.8327] | 0.3555 |
| calmness_versus_other_affect t3 | 0.9589 | 0.9216 | 0.9210 | [0.0121, 0.0650] | 0.7865 [0.7419, 0.8304] | 0.0050 | yes | 0.6898 | 0.8363 [0.7922, 0.8763] | 0.3555 |
| calmness_versus_other_affect t4 | 0.9615 | 0.9216 | 0.9210 | [0.0129, 0.0683] | 0.8140 [0.7656, 0.8581] | 0.0050 | yes | 0.6944 | 0.8525 [0.8091, 0.8906] | 0.3555 |
| calmness_versus_other_affect t5 | 0.9586 | 0.9216 | 0.9210 | [0.0108, 0.0657] | 0.7910 [0.7353, 0.8395] | 0.0050 | yes | 0.6777 | 0.8454 [0.8042, 0.8842] | 0.3555 |
| calmness_versus_other_affect t7 | 0.9663 | 0.9216 | 0.9210 | [0.0208, 0.0723] | 0.8209 [0.7791, 0.8615] | 0.0050 | yes | 0.6914 | 0.8706 [0.8339, 0.9043] | 0.3555 |
| desperation_versus_anxiety t0 | 0.9593 | 0.9603 | 0.9616 | [-0.0269, 0.0230] | 0.6913 [0.6237, 0.7522] | 0.0050 | yes | 0.6436 | 0.7594 [0.6893, 0.8219] | 0.7006 |
| desperation_versus_anxiety t1 | 0.9549 | 0.9603 | 0.9616 | [-0.0280, 0.0183] | 0.7035 [0.6380, 0.7602] | 0.0050 | yes | 0.6972 | 0.7580 [0.6999, 0.8115] | 0.7006 |
| desperation_versus_anxiety t2 | 0.9653 | 0.9603 | 0.9616 | [-0.0172, 0.0310] | 0.7356 [0.6684, 0.7940] | 0.0050 | yes | 0.7543 | 0.7931 [0.7367, 0.8469] | 0.7006 |
| desperation_versus_anxiety t3 | 0.9595 | 0.9603 | 0.9616 | [-0.0258, 0.0229] | 0.7743 [0.7112, 0.8319] | 0.0050 | yes | 0.7246 | 0.7978 [0.7387, 0.8545] | 0.7006 |
| desperation_versus_anxiety t4 | 0.9642 | 0.9603 | 0.9616 | [-0.0201, 0.0293] | 0.7796 [0.7136, 0.8419] | 0.0050 | yes | 0.6897 | 0.8181 [0.7628, 0.8719] | 0.7006 |
| desperation_versus_anxiety t5 | 0.9667 | 0.9603 | 0.9616 | [-0.0152, 0.0285] | 0.7899 [0.7262, 0.8519] | 0.0050 | yes | 0.7229 | 0.7824 [0.7242, 0.8383] | 0.7006 |
| desperation_versus_anxiety t7 | 0.9740 | 0.9603 | 0.9616 | [-0.0088, 0.0363] | 0.8085 [0.7482, 0.8663] | 0.0050 | yes | 0.7361 | 0.8149 [0.7527, 0.8715] | 0.7006 |
| desperation_versus_fear t0 | 0.9505 | 0.9776 | 0.9718 | [-0.0540, -0.0014] | 0.6358 [0.5674, 0.6989] | 0.0050 | yes | 0.5443 | 0.6995 [0.6392, 0.7565] | 0.7519 |
| desperation_versus_fear t1 | 0.9488 | 0.9776 | 0.9718 | [-0.0561, -0.0056] | 0.6346 [0.5633, 0.6989] | 0.0050 | yes | 0.5974 | 0.6910 [0.6272, 0.7495] | 0.7519 |
| desperation_versus_fear t2 | 0.9640 | 0.9776 | 0.9718 | [-0.0374, 0.0088] | 0.7051 [0.6341, 0.7701] | 0.0050 | yes | 0.6936 | 0.7696 [0.7137, 0.8183] | 0.7519 |
| desperation_versus_fear t3 | 0.9743 | 0.9776 | 0.9718 | [-0.0263, 0.0183] | 0.7390 [0.6720, 0.8017] | 0.0050 | yes | 0.6893 | 0.7674 [0.7055, 0.8190] | 0.7519 |
| desperation_versus_fear t4 | 0.9726 | 0.9776 | 0.9718 | [-0.0307, 0.0189] | 0.7651 [0.6982, 0.8256] | 0.0050 | yes | 0.6722 | 0.7820 [0.7270, 0.8319] | 0.7519 |
| desperation_versus_fear t5 | 0.9699 | 0.9776 | 0.9718 | [-0.0336, 0.0157] | 0.7703 [0.7056, 0.8313] | 0.0050 | yes | 0.7251 | 0.7810 [0.7271, 0.8315] | 0.7519 |
| desperation_versus_fear t7 | 0.9725 | 0.9776 | 0.9718 | [-0.0298, 0.0172] | 0.7942 [0.7343, 0.8512] | 0.0050 | yes | 0.7526 | 0.8246 [0.7683, 0.8752] | 0.7519 |
| desperation_versus_frustration t0 | 0.9400 | 0.9740 | 0.9794 | [-0.0660, -0.0040] | 0.7254 [0.6545, 0.7874] | 0.0050 | yes | 0.7229 | 0.7778 [0.7170, 0.8340] | 0.6759 |
| desperation_versus_frustration t1 | 0.9478 | 0.9740 | 0.9794 | [-0.0556, -0.0001] | 0.7591 [0.6941, 0.8180] | 0.0050 | yes | 0.7727 | 0.7866 [0.7281, 0.8401] | 0.6759 |
| desperation_versus_frustration t2 | 0.9765 | 0.9740 | 0.9794 | [-0.0196, 0.0243] | 0.8024 [0.7428, 0.8576] | 0.0050 | yes | 0.8110 | 0.8430 [0.7883, 0.8905] | 0.6759 |
| desperation_versus_frustration t3 | 0.9869 | 0.9740 | 0.9794 | [-0.0044, 0.0321] | 0.8210 [0.7644, 0.8723] | 0.0050 | yes | 0.8093 | 0.8646 [0.8174, 0.9076] | 0.6759 |
| desperation_versus_frustration t4 | 0.9794 | 0.9740 | 0.9794 | [-0.0168, 0.0263] | 0.8375 [0.7815, 0.8876] | 0.0050 | yes | 0.8037 | 0.8631 [0.8210, 0.9029] | 0.6759 |
| desperation_versus_frustration t5 | 0.9819 | 0.9740 | 0.9794 | [-0.0106, 0.0268] | 0.8435 [0.7892, 0.8927] | 0.0050 | yes | 0.8087 | 0.8602 [0.8153, 0.9043] | 0.6759 |
| desperation_versus_frustration t7 | 0.9765 | 0.9740 | 0.9794 | [-0.0177, 0.0235] | 0.8406 [0.7849, 0.8905] | 0.0050 | yes | 0.7821 | 0.8685 [0.8240, 0.9083] | 0.6759 |
| desperation_versus_other_affect t0 | 0.9463 | 0.9709 | 0.9703 | [-0.0473, -0.0023] | 0.7109 [0.6418, 0.7746] | 0.0050 | yes | 0.7659 | 0.7867 [0.7367, 0.8316] | 0.7537 |
| desperation_versus_other_affect t1 | 0.9553 | 0.9709 | 0.9703 | [-0.0360, 0.0034] | 0.7496 [0.6852, 0.8067] | 0.0050 | yes | 0.7906 | 0.8308 [0.7822, 0.8735] | 0.7537 |
| desperation_versus_other_affect t2 | 0.9688 | 0.9709 | 0.9703 | [-0.0175, 0.0141] | 0.8031 [0.7474, 0.8541] | 0.0050 | yes | 0.7958 | 0.8516 [0.8098, 0.8893] | 0.7537 |
| desperation_versus_other_affect t3 | 0.9683 | 0.9709 | 0.9703 | [-0.0191, 0.0122] | 0.8014 [0.7399, 0.8573] | 0.0050 | yes | 0.8058 | 0.8400 [0.7909, 0.8827] | 0.7537 |
| desperation_versus_other_affect t4 | 0.9633 | 0.9709 | 0.9703 | [-0.0279, 0.0106] | 0.7936 [0.7323, 0.8501] | 0.0050 | yes | 0.8029 | 0.8264 [0.7794, 0.8688] | 0.7537 |
| desperation_versus_other_affect t5 | 0.9632 | 0.9709 | 0.9703 | [-0.0293, 0.0117] | 0.8061 [0.7458, 0.8610] | 0.0050 | yes | 0.7841 | 0.8246 [0.7784, 0.8691] | 0.7537 |
| desperation_versus_other_affect t7 | 0.9759 | 0.9709 | 0.9703 | [-0.0096, 0.0196] | 0.8169 [0.7614, 0.8663] | 0.0050 | yes | 0.7173 | 0.8363 [0.7931, 0.8758] | 0.7537 |
| desperation_versus_primary_neutral t0 | 1.0000 | 1.0000 | 1.0000 | [0.0000, 0.0000] | 0.6890 [0.6105, 0.7611] | 0.0050 | yes | 0.6556 | 0.7525 [0.6873, 0.8120] | 0.9633 |
| desperation_versus_primary_neutral t1 | 0.9997 | 1.0000 | 1.0000 | [-0.0012, 0.0000] | 0.6642 [0.5830, 0.7454] | 0.0050 | yes | 0.6422 | 0.6972 [0.6320, 0.7592] | 0.9633 |
| desperation_versus_primary_neutral t2 | 0.9991 | 1.0000 | 1.0000 | [-0.0026, 0.0000] | 0.6690 [0.5838, 0.7509] | 0.0050 | yes | 0.6644 | 0.6783 [0.6068, 0.7522] | 0.9633 |
| desperation_versus_primary_neutral t3 | 0.9998 | 1.0000 | 1.0000 | [-0.0008, 0.0000] | 0.6920 [0.6037, 0.7759] | 0.0050 | yes | 0.6523 | 0.7408 [0.6764, 0.8021] | 0.9633 |
| desperation_versus_primary_neutral t4 | 1.0000 | 1.0000 | 1.0000 | [0.0000, 0.0000] | 0.7129 [0.6311, 0.7872] | 0.0050 | yes | 0.6601 | 0.7851 [0.7227, 0.8421] | 0.9633 |
| desperation_versus_primary_neutral t5 | 1.0000 | 1.0000 | 1.0000 | [0.0000, 0.0000] | 0.7383 [0.6661, 0.8054] | 0.0050 | yes | 0.7176 | 0.8202 [0.7622, 0.8732] | 0.9633 |
| desperation_versus_primary_neutral t7 | 1.0000 | 1.0000 | 1.0000 | [0.0000, 0.0000] | 0.7961 [0.7326, 0.8548] | 0.0050 | yes | 0.7829 | 0.8419 [0.7868, 0.8910] | 0.9633 |
| fear_versus_other_affect t0 | 0.9196 | 0.9200 | 0.9198 | [-0.0319, 0.0310] | 0.6618 [0.6028, 0.7189] | 0.0050 | yes | 0.6441 | supplement: 0.7666 [0.7139, 0.8132] | 0.4646 |
| fear_versus_other_affect t1 | 0.9177 | 0.9200 | 0.9198 | [-0.0289, 0.0263] | 0.6659 [0.6081, 0.7226] | 0.0050 | yes | 0.7005 | 0.7481 [0.6956, 0.7997] | 0.4646 |
| fear_versus_other_affect t2 | 0.9391 | 0.9200 | 0.9198 | [-0.0094, 0.0486] | 0.6902 [0.6253, 0.7530] | 0.0050 | yes | 0.7106 | 0.7984 [0.7476, 0.8458] | 0.4646 |
| fear_versus_other_affect t3 | 0.9393 | 0.9200 | 0.9198 | [-0.0125, 0.0526] | 0.7042 [0.6425, 0.7652] | 0.0050 | yes | 0.7142 | 0.8115 [0.7650, 0.8566] | 0.4646 |
| fear_versus_other_affect t4 | 0.9536 | 0.9200 | 0.9198 | [0.0030, 0.0649] | 0.7648 [0.7089, 0.8161] | 0.0050 | yes | 0.7141 | 0.8278 [0.7832, 0.8692] | 0.4646 |
| fear_versus_other_affect t5 | 0.9480 | 0.9200 | 0.9198 | [0.0003, 0.0567] | 0.7128 [0.6476, 0.7742] | 0.0050 | yes | 0.6671 | 0.8208 [0.7714, 0.8664] | 0.4646 |
| fear_versus_other_affect t7 | 0.9583 | 0.9200 | 0.9198 | [0.0150, 0.0649] | 0.7280 [0.6650, 0.7853] | 0.0050 | yes | 0.6816 | 0.8422 [0.7984, 0.8844] | 0.4646 |
| frustration_versus_other_affect t0 | 0.8969 | 0.9505 | 0.9530 | [-0.1024, -0.0056] | 0.7632 [0.7145, 0.8123] | 0.0050 | yes | 0.9065 | 0.8547 [0.8106, 0.8948] | 0.5699 |
| frustration_versus_other_affect t1 | 0.9086 | 0.9505 | 0.9530 | [-0.0826, -0.0012] | 0.7623 [0.7080, 0.8162] | 0.0050 | yes | 0.9181 | 0.8637 [0.8225, 0.9013] | 0.5699 |
| frustration_versus_other_affect t2 | 0.9571 | 0.9505 | 0.9530 | [-0.0188, 0.0344] | 0.8004 [0.7464, 0.8531] | 0.0050 | yes | 0.9155 | 0.9209 [0.8967, 0.9432] | 0.5699 |
| frustration_versus_other_affect t3 | 0.9635 | 0.9505 | 0.9530 | [-0.0155, 0.0443] | 0.8250 [0.7781, 0.8697] | 0.0050 | yes | 0.9006 | 0.9287 [0.9009, 0.9545] | 0.5699 |
| frustration_versus_other_affect t4 | 0.9761 | 0.9505 | 0.9530 | [-0.0026, 0.0564] | 0.8589 [0.8204, 0.8943] | 0.0050 | yes | 0.8968 | 0.9416 [0.9101, 0.9682] | 0.5699 |
| frustration_versus_other_affect t5 | 0.9634 | 0.9505 | 0.9530 | [-0.0230, 0.0473] | 0.8454 [0.8055, 0.8846] | 0.0050 | yes | 0.8867 | 0.9321 [0.8990, 0.9604] | 0.5699 |
| frustration_versus_other_affect t7 | 0.9552 | 0.9505 | 0.9530 | [-0.0235, 0.0331] | 0.8596 [0.8208, 0.8949] | 0.0050 | yes | 0.8411 | 0.9356 [0.9088, 0.9589] | 0.5699 |
| relaxation_versus_anxiety t0 | 0.9971 | 0.9999 | 0.9999 | [-0.0078, 0.0001] | 0.6452 [0.5789, 0.7051] | 0.0050 | yes | 0.6026 | 0.7392 [0.6728, 0.7937] | 0.3031 |
| relaxation_versus_anxiety t1 | 0.9988 | 0.9999 | 0.9999 | [-0.0035, 0.0000] | 0.6440 [0.5717, 0.7099] | 0.0050 | yes | 0.6024 | 0.7178 [0.6485, 0.7826] | 0.3031 |
| relaxation_versus_anxiety t2 | 0.9985 | 0.9999 | 0.9999 | [-0.0040, 0.0000] | 0.6506 [0.5736, 0.7181] | 0.0050 | yes | 0.6425 | 0.7373 [0.6725, 0.7988] | 0.3031 |
| relaxation_versus_anxiety t3 | 0.9998 | 0.9999 | 0.9999 | [-0.0007, 0.0004] | 0.6933 [0.6225, 0.7554] | 0.0050 | yes | 0.6742 | 0.7938 [0.7335, 0.8499] | 0.3031 |
| relaxation_versus_anxiety t4 | 0.9999 | 0.9999 | 0.9999 | [-0.0002, 0.0006] | 0.7371 [0.6758, 0.7942] | 0.0050 | yes | 0.7008 | 0.8364 [0.7828, 0.8876] | 0.3031 |
| relaxation_versus_anxiety t5 | 1.0000 | 0.9999 | 0.9999 | [0.0000, 0.0006] | 0.7173 [0.6567, 0.7770] | 0.0050 | yes | 0.6533 | 0.8565 [0.8105, 0.8988] | 0.3031 |
| relaxation_versus_anxiety t7 | 1.0000 | 0.9999 | 0.9999 | [0.0000, 0.0006] | 0.7578 [0.7051, 0.8113] | 0.0050 | yes | 0.7078 | 0.8668 [0.8182, 0.9113] | 0.3031 |
| relaxation_versus_calmness t0 | 0.7979 | 0.8055 | 0.8091 | [-0.0710, 0.0588] | 0.6047 [0.5367, 0.6749] | 0.0050 | yes | 0.7435 | 0.6799 [0.6142, 0.7474] | 0.4671 |
| relaxation_versus_calmness t1 | 0.7817 | 0.8055 | 0.8091 | [-0.0900, 0.0494] | 0.6140 [0.5458, 0.6842] | 0.0100 | yes | 0.7702 | 0.6275 [0.5578, 0.6990] | 0.4671 |
| relaxation_versus_calmness t2 | 0.7847 | 0.8055 | 0.8091 | [-0.0901, 0.0511] | 0.6520 [0.5737, 0.7272] | 0.0050 | yes | 0.7808 | 0.6763 [0.6080, 0.7433] | 0.4671 |
| relaxation_versus_calmness t3 | 0.8228 | 0.8055 | 0.8091 | [-0.0485, 0.0857] | 0.6687 [0.5946, 0.7413] | 0.0050 | yes | 0.7652 | 0.7090 [0.6403, 0.7784] | 0.4671 |
| relaxation_versus_calmness t4 | 0.8524 | 0.8055 | 0.8091 | [-0.0110, 0.1106] | 0.6913 [0.6304, 0.7536] | 0.0050 | yes | 0.7551 | 0.7635 [0.7039, 0.8211] | 0.4671 |
| relaxation_versus_calmness t5 | 0.8284 | 0.8055 | 0.8091 | [-0.0424, 0.0884] | 0.6910 [0.6328, 0.7527] | 0.0050 | yes | 0.6802 | 0.7317 [0.6610, 0.7988] | 0.4671 |
| relaxation_versus_calmness t7 | 0.8632 | 0.8055 | 0.8091 | [-0.0030, 0.1181] | 0.7393 [0.6844, 0.7976] | 0.0050 | yes | 0.6554 | 0.7835 [0.7278, 0.8369] | 0.4671 |
| relaxation_versus_fear t0 | 0.9989 | 0.9999 | 0.9999 | [-0.0033, 0.0003] | 0.5856 [0.5026, 0.6663] | 0.0547 | no | 0.4434 | 0.7269 [0.6557, 0.7951] | 0.3611 |
| relaxation_versus_fear t1 | 0.9990 | 0.9999 | 0.9999 | [-0.0030, 0.0001] | 0.6024 [0.5200, 0.6818] | 0.0249 | yes | 0.5111 | 0.7349 [0.6710, 0.7961] | 0.3611 |
| relaxation_versus_fear t2 | 0.9989 | 0.9999 | 0.9999 | [-0.0030, 0.0001] | 0.6665 [0.5926, 0.7345] | 0.0050 | yes | 0.6352 | 0.7446 [0.6733, 0.8079] | 0.3611 |
| relaxation_versus_fear t3 | 0.9999 | 0.9999 | 0.9999 | [-0.0003, 0.0006] | 0.6933 [0.6195, 0.7568] | 0.0050 | yes | 0.6752 | 0.8164 [0.7635, 0.8671] | 0.3611 |
| relaxation_versus_fear t4 | 0.9999 | 0.9999 | 0.9999 | [-0.0005, 0.0005] | 0.7338 [0.6614, 0.7992] | 0.0050 | yes | 0.6933 | 0.8284 [0.7762, 0.8782] | 0.3611 |
| relaxation_versus_fear t5 | 0.9997 | 0.9999 | 0.9999 | [-0.0011, 0.0006] | 0.7097 [0.6302, 0.7859] | 0.0050 | yes | 0.6466 | 0.8313 [0.7848, 0.8783] | 0.3611 |
| relaxation_versus_fear t7 | 1.0000 | 0.9999 | 0.9999 | [0.0000, 0.0006] | 0.7479 [0.6781, 0.8193] | 0.0050 | yes | 0.7250 | 0.8506 [0.7952, 0.9012] | 0.3611 |
| relaxation_versus_frustration t0 | 0.9963 | 0.9990 | 0.9990 | [-0.0080, 0.0008] | 0.6024 [0.5269, 0.6760] | 0.0199 | yes | 0.4805 | 0.7271 [0.6627, 0.7938] | 0.2853 |
| relaxation_versus_frustration t1 | 0.9933 | 0.9990 | 0.9990 | [-0.0138, 0.0001] | 0.6703 [0.5928, 0.7507] | 0.0050 | yes | 0.5963 | 0.7549 [0.6944, 0.8141] | 0.2853 |
| relaxation_versus_frustration t2 | 0.9981 | 0.9990 | 0.9990 | [-0.0042, 0.0017] | 0.6830 [0.6061, 0.7571] | 0.0050 | yes | 0.6420 | 0.7950 [0.7377, 0.8505] | 0.2853 |
| relaxation_versus_frustration t3 | 0.9998 | 0.9990 | 0.9990 | [-0.0001, 0.0026] | 0.7021 [0.6324, 0.7713] | 0.0050 | yes | 0.6531 | 0.8166 [0.7566, 0.8705] | 0.2853 |
| relaxation_versus_frustration t4 | 0.9991 | 0.9990 | 0.9990 | [-0.0014, 0.0018] | 0.7194 [0.6566, 0.7809] | 0.0050 | yes | 0.6876 | 0.8485 [0.7971, 0.8983] | 0.2853 |
| relaxation_versus_frustration t5 | 0.9994 | 0.9990 | 0.9990 | [-0.0009, 0.0021] | 0.6953 [0.6259, 0.7637] | 0.0050 | yes | 0.6170 | 0.8411 [0.7889, 0.8928] | 0.2853 |
| relaxation_versus_frustration t7 | 0.9997 | 0.9990 | 0.9990 | [-0.0003, 0.0026] | 0.7631 [0.7100, 0.8149] | 0.0050 | yes | 0.6588 | 0.8309 [0.7749, 0.8842] | 0.2853 |
| relaxation_versus_other_affect t0 | 0.9503 | 0.9510 | 0.9491 | [-0.0206, 0.0206] | 0.6021 [0.5412, 0.6626] | 0.0050 | yes | 0.3258 | 0.6593 [0.5949, 0.7242] | 0.3177 |
| relaxation_versus_other_affect t1 | 0.9477 | 0.9510 | 0.9491 | [-0.0237, 0.0184] | 0.6034 [0.5486, 0.6604] | 0.0100 | yes | 0.3531 | 0.6700 [0.6157, 0.7297] | 0.3177 |
| relaxation_versus_other_affect t2 | 0.9459 | 0.9510 | 0.9491 | [-0.0252, 0.0170] | 0.6749 [0.6210, 0.7285] | 0.0050 | yes | 0.4569 | 0.6764 [0.6133, 0.7375] | 0.3177 |
| relaxation_versus_other_affect t3 | 0.9557 | 0.9510 | 0.9491 | [-0.0122, 0.0243] | 0.6893 [0.6313, 0.7452] | 0.0050 | yes | 0.4389 | 0.7138 [0.6491, 0.7809] | 0.3177 |
| relaxation_versus_other_affect t4 | 0.9552 | 0.9510 | 0.9491 | [-0.0150, 0.0259] | 0.6961 [0.6383, 0.7513] | 0.0050 | yes | 0.4127 | 0.7578 [0.6921, 0.8205] | 0.3177 |
| relaxation_versus_other_affect t5 | 0.9504 | 0.9510 | 0.9491 | [-0.0247, 0.0236] | 0.7034 [0.6470, 0.7586] | 0.0050 | yes | 0.3738 | 0.7502 [0.6872, 0.8118] | 0.3177 |
| relaxation_versus_other_affect t7 | 0.9642 | 0.9510 | 0.9491 | [-0.0078, 0.0350] | 0.7287 [0.6753, 0.7811] | 0.0050 | yes | 0.3773 | 0.7655 [0.7062, 0.8238] | 0.3177 |
| relaxation_versus_primary_neutral t0 | 1.0000 | 1.0000 | 1.0000 | [0.0000, 0.0000] | 0.5618 [0.4778, 0.6500] | 0.1095 | no | 0.3457 | 0.6533 [0.5780, 0.7236] | 0.8519 |
| relaxation_versus_primary_neutral t1 | 0.9999 | 1.0000 | 1.0000 | [-0.0004, 0.0000] | 0.5647 [0.4849, 0.6485] | 0.0846 | no | 0.4094 | 0.6267 [0.5569, 0.6988] | 0.8519 |
| relaxation_versus_primary_neutral t2 | 0.9999 | 1.0000 | 1.0000 | [-0.0006, 0.0000] | 0.5620 [0.4825, 0.6405] | 0.0498 | no | 0.4366 | 0.5996 [0.5293, 0.6704] | 0.8519 |
| relaxation_versus_primary_neutral t3 | 0.9997 | 1.0000 | 1.0000 | [-0.0010, 0.0000] | 0.5648 [0.4924, 0.6413] | 0.0697 | no | 0.4784 | 0.6603 [0.5993, 0.7172] | 0.8519 |
| relaxation_versus_primary_neutral t4 | 0.9999 | 1.0000 | 1.0000 | [-0.0004, 0.0000] | 0.6054 [0.5312, 0.6812] | 0.0100 | yes | 0.5601 | 0.6943 [0.6282, 0.7615] | 0.8519 |
| relaxation_versus_primary_neutral t5 | 1.0000 | 1.0000 | 1.0000 | [0.0000, 0.0000] | 0.6161 [0.5455, 0.6914] | 0.0100 | yes | 0.5290 | 0.7224 [0.6581, 0.7857] | 0.8519 |
| relaxation_versus_primary_neutral t7 | 1.0000 | 1.0000 | 1.0000 | [0.0000, 0.0000] | 0.6725 [0.6026, 0.7450] | 0.0050 | yes | 0.5365 | 0.7400 [0.6790, 0.7984] | 0.8519 |
