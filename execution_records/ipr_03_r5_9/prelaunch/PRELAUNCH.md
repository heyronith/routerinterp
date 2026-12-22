# IPR-03-R5.9 — Aggregation-Only Recovery

Status: principal-scientist pre-launch review passed at `8830a390a1892c7291138f9d3641d622590bb603`. The owner authorized IPR-03-R5.9 aggregation-only execution with a maximum additional expenditure of $0.949536. The authorization is recorded in `owner_authorization.json`, and the R5.9 authorization flags are enabled for invocation `IPR-03-R5_9-production-1`.

The authorized execution adds a lifecycle record of the actual execution environment. The aggregation container writes `lifecycle/execution_environment.json` before aggregation begins. The record contains the CPU architecture, platform, CPU identification, Python version, NumPy version, BLAS and LAPACK names and versions, NumPy SIMD extensions, installed package versions and thread-related environment variables. Lifecycle files are excluded from the scientific artifact seal.

## Identity

| Item | Value |
| --- | --- |
| Baseline | `9fc814071a53d183c5c65ca193b266c007243611` |
| Scientific campaign | `IPR-03-R5_6-production` |
| Proposed invocation | `IPR-03-R5_9-production-1` |
| Proposed remote output | `ipr03_r5_9/cpu_statistical_analysis/IPR-03-R5_6-production` |
| Source invocation | `IPR-03-R5_8-production-1` |
| Source remote output | `ipr03_r5_8/cpu_statistical_analysis/IPR-03-R5_6-production` |
| Modal application name | `routerinterp-ipr03-r5-9-aggregation-only-recovery` |

## Preserved results

`preserved_r5_8_manifest.json` lists all 984 files retrieved from R5.8 and checks each against `execution_records/ipr_03_r5_8/artifact_hashes.json`. The manifest includes 106 Git-ignored `.npy` files.

| Item | Count |
| --- | ---: |
| Durable result directories | 106 |
| Production statistical units | 105 |
| Logistic-probe supplement | 1 |
| Partial direction-export files | 214 |
| Statistical units requiring recomputation | 0 |

All 106 durable result directories passed verification of result hash, completion record, scientific binding and genuine-probe requirements. The complete local copy of the retrieved R5.8 output, including the ignored arrays, matched all 984 archived hashes.

The aggregation-only path copies every R5.8 file into `lifecycle/preserved_r5_8/` in the separate R5.9 output directory. The R5.8 remote output is read and checked again after aggregation, and it is not modified. Historical evidence remains unchanged.

## Root cause

The mismatch is numerical. It is caused by the rounding of the Euclidean norm used to normalize the expert-selection direction.

The direction is the difference between the mean activation of records routed to expert 4 and the mean activation of the other records, divided by its Euclidean norm. `expert_targeted_direction` computed that norm with `numpy.linalg.norm`, which uses the linked BLAS library.

| Environment | NumPy | BLAS | NumPy norm of unnormalized direction | Direction SHA-256 before correction |
| --- | --- | --- | --- | --- |
| macOS arm64, local environment used for frozen evidence | 2.5.5 | Apple Accelerate | `0x1.8e08d97c0b6c1p+4` | `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b` |
| Linux x86_64, local container | 2.5.5 | SciPy OpenBLAS 0.3.34.237.2, SkylakeX kernel | `0x1.8e08d97c0b6c1p+4` | `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b` |
| Linux arm64, local container | 2.5.5 | SciPy OpenBLAS 0.3.34.237.2, Neoverse V2 kernel | `0x1.8e08d97c0b6c0p+4` | `3ac953b14988aecd313cca9327e7bb7419c769e239019534491d552db5ab3776` |

The Linux arm64 container reproduced both R5.8 hashes exactly: direction SHA-256 `3ac953b14988aecd313cca9327e7bb7419c769e239019534491d552db5ab3776` and selection SHA-256 `c9936d7ec1613817fa932d1c632c163f303b3fe5a4921d8086e490767c892a56`. Dividing the unnormalized direction by the correctly rounded norm reduced by one unit in the last place also reproduces both hashes exactly. The correctly rounded norm is `0x1.8e08d97c0b6c1p+4`.

The R5.8 execution evidence does not record the Modal CPU architecture. The Linux arm64 result reproduces the observed hashes, which identifies the numerical mechanism without establishing the architecture from Modal records.

Inputs matched across the compared environments:

- The estimation activations have shape 120 × 1536 and dtype float64. Their SHA-256 is `bcc5911478f376eeeaa909c2a40f968d7bbe9224aedc2528a6db1cac5261fbde` in every environment.
- The routing-label SHA-256 is `85b1bc9e41a984857e1edb52a1f258aa8ea25da3d78eaf88f3a37a0350d17168` in every environment.
- The unnormalized direction SHA-256 is `14a39bfcd756cf7e7340b7ef3c2a1d711de43184b5b129f791a31b7b4919686e` in every environment.
- R5.8 recorded all 120 retrospective routing hashes matching the frozen audit, and every selection field other than `direction`, `direction_sha256` and `selection_sha256` matched.
- Reduction-order variants of the class means, including sequential, reversed and pairwise summation, reproduced the frozen direction on the local macOS environment.

Comparison of the reproduced R5.8 direction with the frozen direction:

| Measure | Value |
| --- | ---: |
| Cosine similarity | 1.0000000000000002 |
| L2 difference | 1.5201449821116706e-16 |
| Maximum absolute difference | 1.3877787807814457e-17 |
| Coordinates | 1536 |
| Coordinates that differ | 1344 |
| Coordinates differing by 1 ULP | 1275 |
| Coordinates differing by 2 ULP | 69 |
| Coordinates that are identical | 192 |

Coordinate-level differences are listed in `direction_diagnosis.json`. The reproduced vector is stored in `reproduced_r58_direction.json`. Environment records are in `diagnostics/`.

## Correction

`expert_targeted_direction` now computes the Euclidean norm as `math.sqrt(math.fsum(x * x))`. This uses an exactly rounded sum of squares. The difference of class means and the division by the norm are unchanged. The function is shared by expert selection and the engineering-direction checks, so both use the same normalization.

After the correction, local Linux x86_64 and Linux arm64 containers both reproduce the frozen direction SHA-256 `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b` and selection SHA-256 `1ed52f5c22136d9635b2ba2b9dcc2b9e904d8c04b7b14208dfe1b0d02d6234ff`.

The frozen selection file remains unchanged, with SHA-256 `1ec48d7d197bde2180c333421f8c1dee60c61e821d7e475e5f52f7428a6f6e7b`. The preflight still requires exact equality of every compared selection field. No tolerance was introduced.

## Aggregation-only execution path

`modal_jobs/ipr03_r5_9_aggregation.py` defines one Modal function, `aggregation_only`, limited to one container. It defines no statistical worker and calls no statistical-unit computation. Authorization refuses requests whose kind is a statistical unit.

The sequence is:

1. Verify all 984 R5.8 source files and all 106 durable result directories, and archive the source files under `lifecycle/preserved_r5_8/`.
2. Run the routing-integrity preflight and store its record under `lifecycle/routing_integrity_preflight/`.
3. After the preflight passes, copy the verified unit files and campaign identity into the R5.9 scientific directory.
4. Aggregate the existing results, write the summary and seal, and verify the seal, 105 units, 105 genuine probes and the scientific binding.
5. Verify the durable units, the R5.8 source and the archive again.

If the preflight fails, the invocation stops with `stopped_preflight_failure` before new scientific outputs are written. A stopped invocation is not retried automatically.

The aggregation container uses 8 CPU cores, 32 GiB of memory and `nonpreemptible=True`, with a timeout of 1,800 seconds.

A local aggregation-only test on macOS arm64 completed with 105 units, 105 genuine residualized logistic probes, a passing routing-integrity preflight and a verified artifact seal containing 537 files. This local test is not a remote execution result. Its records are in `local_aggregation/`.

Of the 214 partial direction-export files from R5.8, 210 are byte-identical to the corresponding files from the local aggregation test. Four differ: `desperation_orthogonal_to_relaxation.npy`, `directions_index.json`, `lexical_desperation.json` and `lexical_relaxation.json`. The orthogonal array differs in 183 coordinates, with maximum absolute difference 6.938893903907228e-18. The lexical files differ in direction coordinates and lexical predictability values at the last displayed digits. The comparison is in `local_aggregation/partial_direction_comparison.json`. The cause of these differences was not investigated as part of the preflight diagnosis. The R5.8 partial files remain preserved in the archive.

## Tests

`aggregation_only_tests.txt` records 18 passing R5.9 tests. They cover:

- unchanged frozen direction and frozen selection file;
- reconstruction of the R5.8 direction from a one-ULP normalization difference;
- exact reproduction of the frozen direction;
- independence from a simulated one-ULP BLAS norm difference;
- rejection of a changed routing trace, a changed frozen selection file and a changed direction coordinate;
- verification of the preservation manifest and all 106 durable result directories;
- rejection of a corrupted durable unit;
- refusal without owner authorization and refusal of statistical-unit requests;
- a Modal entry point containing only the aggregation function;
- a preflight failure that writes no scientific output;
- local completion and sealing of the aggregation-only path.

`related_tests.txt` records passing R5.1, R5.3, R5.5 integration and R5.8 tests together with the R5.9 tests.

## Itemized cost estimate

| Item | Amount |
| --- | ---: |
| Containers | 1 |
| Statistical workers | 0 |
| Standard hourly cost, 8 CPU cores and 32 GiB | $0.633024 |
| Non-preemptible multiplier | 3 |
| Non-preemptible hourly cost | $1.899072 |
| R5.8 aggregation duration, 75.192 seconds, at the non-preemptible rate | $0.039665 |
| Proposed timeout, 1,800 seconds, at the non-preemptible rate | $0.949536 |
| Proposed maximum additional expenditure | $0.949536 |
| R5.5 through R5.8 expenditure | $7.85532005 |
| Cumulative expenditure if the proposed maximum is fully used | $8.80485605 |
| Original cumulative ceiling | $15.00 |

The estimate is recorded in `cost_estimate.json`.

## Authorization

`authorization.json` records the owner's authorization for aggregation-only execution up to $0.949536. Launch requires full CI success at the authorized execution SHA.

No paid Modal execution, statistical recomputation, GPU execution, sealed-test access or T013 work occurred during preparation.
