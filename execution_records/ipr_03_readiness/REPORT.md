# IPR-03 consolidated remediation and Phase 4 readiness

Baseline: `72f0056b9c59eb29fc4e29abf8487885d2380edb`.

Status: submitted for independent principal-scientist review and explicit owner expenditure authorization. No paid execution was launched. The sealed test partition was not accessed. T013 interventions were not initiated.

IPR-03 remains **not cleared**.

## 1. Resolved issues and supporting evidence

### Direction-lock discrepancies

The final R5.9 direction exports and archived R5.8 partial exports agree byte for byte for 210 of 214 direction files. Four files differ:

| File | R5.8 partial SHA-256 | R5.9 final SHA-256 |
| --- | --- | --- |
| `desperation_orthogonal_to_relaxation.npy` | `70db4e1785488e0e2eb77c51d0ef24b873dc314c5db4cb32a6473d4597ec8a01` | `cf27aba24b1453b3b63832e214918014a79967b68ad2b265c585fe5ddbc899e5` |
| `directions_index.json` | `7f83bf505428f5e0d673b46d19ac1040cdc12d5e1c3d23903b36c07093204fab` | `e8507398d5dff89d6a884141a3d3639c47e9532a4e4de75bce5d77a7bd20d094` |
| `lexical_desperation.json` | `71f81116943f5818cc9b0d059d46c1a755cb66c858e62c9d332118d018d31f29` | `17afd9b4d4bef008c39326eedb4d1debd2aeb2401fb47a2cfc13502a77308451` |
| `lexical_relaxation.json` | `81426a4eee337fb04241d2f255b5366a582648f381799901fff1e8e898ec8f5e` | `9241f559922282e0a505192581a9068eb781470e173bfcfa2ab8ca6cbdaab9d9` |

The orthogonal array differs in 1,070 of 1,536 coordinates, each by one unit in the last place. Maximum absolute difference is 1.3877787807814457e-17. L2 difference is 1.2987652857545073e-16. Cosine similarity is 1.0000000000000002. No coordinate changes sign.

Lexical desperation has 17 of 32 direction hashes identical. Lexical relaxation has 19 of 32 identical. Differing lexical coordinates differ by at most 2.7755575615628914e-17. Minimum cosine similarity is 0.9999999999999998. Nonzero support and direction order are unchanged. Predictability metrics differ by at most 1.6653345369377348e-16.

The orthogonal projection uses `np.dot` and `np.linalg.norm`. Lexical normalization uses `np.linalg.norm`. Lexical predictability uses matrix products and `np.corrcoef`. These operations can depend on BLAS implementation and CPU kernel selection. Diagnostic runs showed that Linux arm64 reproduced the archived orthogonal array and all lexical direction hashes, while changing `OPENBLAS_CORETYPE` changed coordinates. Thread count did not explain the remaining lexical metric differences on Linux arm64.

Scientific equivalence and bitwise reproducibility are separate. The four differences are scientifically equivalent at the observed numerical scale. Bitwise identity across environments is absent. Exact hashes remain appropriate for verifying an immutable stored artifact.

### Canonical direction artifacts

`execution_records/ipr_03_canonical_directions/` contains byte-for-byte copies of all 214 sealed R5.9 direction files, including 106 `.npy` arrays, together with the source artifact lock and artifact seal.

- Manifest: `execution_records/ipr_03_canonical_directions/canonical_manifest.json`
- Manifest SHA-256: `421c4aba1748fd46584bf9c6d7ca8d402f7c2e6dbc148f734d448468f4bea60c`
- Artifact lock SHA-256: `4a62635aaf9dede5cb4091a09f680a7c22120be619b6b06f8c32627425bee5fa`
- All 214 copied direction files match the source seal.

`.gitignore` now permits the canonical `.npy` files to be tracked, so a clean checkout can contain them. Historical R5.8 partial files and their hashes remain unchanged.

`src/routerinterp/representations/ipr03_r5/canonical_directions.py` verifies the pinned manifest, every file hash and size, unexpected files, source-seal agreement and the artifact-lock digest. It loads canonical arrays and JSON exports only after verification.

The pretrained GPU engineering worker loads the frozen expert-selection direction and verifies file SHA-256 `1ec48d7d197bde2180c333421f8c1dee60c61e821d7e475e5f52f7428a6f6e7b` and direction SHA-256 `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b`. It passes that frozen vector to the engineering campaign. The Modal stage image includes the canonical direction directory and frozen expert selection.

All 105 exported steering arrays equal the steering vectors in their unit results.

**Recommendation:** accept the sealed R5.9 direction exports, preserved as the proposed canonical set, as the immutable direction artifacts for subsequent experiments. Acceptance is reserved for independent principal-scientist review.

### Downstream numerical audit

BF16 realization checks, control matching and engineering summaries use `np.linalg.norm` and dot products. Their acceptance thresholds are 0.95 for norm ratio and cosine, and 0.05 relative error for control norm matching. Unit-in-the-last-place variation is far below those thresholds unless a value lies extremely close to a threshold. Exact artifact identity is protected by loading frozen files and checking hashes.

The control-matching simulation previously added the requested perturbation in float32. The intervention casts the perturbation to the carried-state dtype before addition. The simulation now casts the requested perturbation to BF16 before addition, matching that operation on the torch path.

### Engineering implementation

- Rejected treatment and control realizations are recorded in `rejected_realizations` and retained in archives. Production workload validation still rejects incomplete or unaccepted P2-F2 realizations.
- Unmatched controls are marked unmatched and recorded. Production validation rejects incomplete control matching.
- Condition C realized perturbation is archived separately.
- Condition C is compared with condition A routing, and condition D with condition B routing, at the measurement window.
- Prompt archives retain global prompt indices across chunks.
- Student-t critical values are used for dose intervals. If SciPy is unavailable, tabulated critical values cover degrees of freedom 1–30.
- The merged engineering result records whether the paired comparison lower bound is above zero.
- The merged result is written before final gate validation, preserving measurements if validation fails.
- Volume commit failures during successful GPU completion propagate.

### Routing and recovery

- Matching output now separately counts records in topic and last-token cells that lack the other category. Existing attrition fields retain their previous definitions.
- Interrupted re-extraction can recover a verified trace whose manifest entry was not written, after verifying its activation array.
- Re-extraction writes activation, trace and manifest files through temporary files and replacement.
- A later assigned GPU chunk can continue a campaign with existing checkpoints. Loaded checkpoints require matching SHA-256 sidecars.
- GPU engineering and routing re-extraction launches record the execution SHA, require a clean tracked checkout, refuse duplicate invocation evidence, disable automatic retries and limit execution to one container.
- These launches refuse reservation when the project budget ledger is missing.

## 2. Complete F1–F4 acceptance matrix

| Criterion | Status | Evidence or remaining requirement |
| --- | --- | --- |
| AC1.1 | Satisfied for CI-based flags; boundary wording recorded in scientific audit | Paired exceedance flags agree with lower bounds above zero. Scientific audit records “F9 lexical specificity: not met”. |
| AC1.2 | Reporting satisfied; numerical rule met for primary constructs at iteration 0 | Residualized directions reported across candidate iterations. Permutations reuse a cached residualizer, which is a limitation. |
| AC1.3 | Satisfied as to ensemble size, pending lock acceptance | Desperation and relaxation lexical ensembles each contain 32 directions. |
| AC1.4 | Pending external acceptance | Canonical files are frozen by hash and proposed for acceptance. |
| AC2.1 | Satisfied | Nine named contrasts computed at seven iterations. |
| AC2.2 | Present, pending lock acceptance | Discriminant direction exports included in canonical set. |
| AC2.3 | Satisfied under recorded rule | Pipeline applies narrowing labels from required discriminant comparisons. |
| AC2.4 | Satisfied, pending lock acceptance | Cosine matrix reported; orthogonal secondary target registered. |
| AC3.1 | Specified in methodology lock | Policy is `last_story_token` for the listed uses. Tagged commit remains absent. |
| AC3.2 | Unsatisfied as implementation | Lock specifies statistic, grid, ensembles, topic-clustered inference, Holm correction and minimum effect. Covariance-shaped and non-affective semantic intervention ensembles are not constructed for F-N2. Topic-clustered inference and Holm correction are not implemented in the F-N2 operations. |
| AC3.3 | Unsatisfied | Lock specifies baseline-centered signed shifts and held-out validation-topic generalization. Validation-topic routing evaluation is absent. Pattern code uses cosine thresholds 0.9 and 0.05 that are not stated in the lock; their use requires review. |
| AC3.4 | Unsatisfied | Routing differences exist for 3 of 6 natural contrasts. Desperation versus anxiety, desperation versus fear, and relaxation versus anxiety lack category traces. Remaining extraction is prepared. |
| AC3.5 | Partially specified | Decision table and secondary router-logit-matched interpretation are in the lock. Covariance-shaped ensemble is unavailable to the decision procedure. |
| AC3.6 | Lock enforcement implemented; tagged commit absent | Methodology lock is loaded by hash. Repository has no Git tags. |
| P2-F1 | Unevaluated on pretrained model; implementation prepared | No completed pretrained engineering gate result. |
| P2-F2 | Unevaluated on pretrained model; implementation prepared | No completed pretrained realization archive. Minimum dose is not numerically pre-registered. |

## 3. Scientific findings and limitations

The full audit is in `SCIENTIFIC_AUDIT.md`, with all 105 units in `statistical_unit_audit.json`.

At iteration 0, desperation versus other affect has probe AUROC 0.9463 and TF-IDF AUROC 0.9709. Its paired probe-minus-TF-IDF interval is [-0.0473, -0.0023]. Relaxation versus other affect has probe AUROC 0.9503 and TF-IDF AUROC 0.9510.

Residualized desperation versus other affect has AUROC 0.7109 [0.6418, 0.7746], p = 0.0050. Residualized relaxation versus other affect has AUROC 0.6021 [0.5412, 0.6626], p = 0.0050.

The required discriminant comparisons meet the AC1.2 numerical rule at iteration 0. Lexical specificity under F9 remains unmet because the primary activation probes do not exceed lexical baselines. Residualization alone does not establish affect specificity.

All analyzed records belong to discovery. Session provenance cannot exclude confounding shared by that source. Length is predictive for several contrasts, including neutral comparisons.

## 4. Remaining blockers requiring external decisions

1. Accept or reject the proposed canonical R5.9 direction set.
2. Decide whether permutation inference with a residualizer cached across permutations is acceptable under AC1.2.
3. Decide the treatment of pattern thresholds 0.9 and 0.05, which are absent from the methodology lock.
4. Approve implementation definitions for covariance-shaped and non-affective semantic intervention control ensembles, topic-clustered inference and multiplicity, if existing specifications do not determine them.
5. Pre-register the numerical minimum dose for P2-F2. The criterion requires a minimum dose at which realized/requested ≥ 0.95 and cosine ≥ 0.95. No numerical dose is fixed here.
6. Decide whether held-out validation-topic generalization for AC3.3 requires validation routing extraction. No validation routing traces were identified. This preparation did not access validation or sealed test data.
7. Authorize the remaining paid stages and ceilings.
8. Create the required tagged commit after review, before any T013 forward pass.

## 5. Proposed execution SHA and CI evidence

The proposed execution state is the commit containing this readiness package on `main`. Its SHA and full CI results are reported after push, because the commit identifier includes this report.

Paid authorization flags for IPR-03 remain disabled.

## 6. Complete remaining compute plan and budget

See `EXECUTION_PLAN.md`.

| Stage | Projected cost | Proposed ceiling |
| --- | ---: | ---: |
| Routing re-extraction of 600 discovery records | $0.69237000 | $1.39 |
| Pretrained GPU P2-F1/P2-F2 validation | $1.96060257 | $2.95 |
| Local F3 evidence assembly | $0 | $0 |
| Cumulative | $2.65297257 | $4.34 |

No expenditure is authorized by this report.

## 7. Recommendation

Proceed to independent principal-scientist review of the direction-lock recommendation, scientific audit and remaining F3/F4 decisions. The project is prepared for review of remaining execution, but it is not ready for IPR-03 clearance or T013. F3 remains incomplete, and P2-F1 and P2-F2 remain empirically unevaluated.

Stop for independent principal-scientist review and explicit owner expenditure authorization.
