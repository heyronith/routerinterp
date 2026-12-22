# IPR-03-R5.9 — Aggregation-Only Recovery

Status: aggregation completed. The routing-integrity preflight passed with exact selection equality, and the final scientific artifact seal verified. The seal covers 105 statistical units and 105 genuine residualized logistic probes.

The direction lock is not accepted. Four final direction-export files differ from the archived R5.8 partial outputs. Those differences are recorded below and submitted for independent scientific audit. IPR-03 remains uncleared.

## Execution identity

| Item | Value |
| --- | --- |
| Campaign | `IPR-03-R5_6-production` |
| Invocation | `IPR-03-R5_9-production-1` |
| Reviewed implementation commit | `8830a390a1892c7291138f9d3641d622590bb603` |
| Execution SHA | `60e526d017a2975f445800eefdc3c44816a8796d` |
| Full validation at execution SHA | [run 51116152601](https://github.com/heyronith/routerinterp/actions/runs/51116152601), success |
| Fast validation at execution SHA | [run 51116152595](https://github.com/heyronith/routerinterp/actions/runs/51116152595), success |
| Modal application | `ap-SelmZlgYHtoA4TazpEEeM2` |
| Aggregation function call | `fc-01MAFBKBFYSDAGS0NN94R6KA2R` |
| Container | `ta-01MAFBKBSXP1M4FK8Z0RJR6Q0R` |
| Application created | 2026-12-22 11:08:13 CST |
| Application stopped | 2026-12-22 11:11:42 CST |

The owner authorized a maximum additional expenditure of $0.949536 and reported that principal-scientist pre-launch review passed at `8830a390a1892c7291138f9d3641d622590bb603`. The authorization is recorded in `prelaunch/owner_authorization.json`.

The execution SHA adds lifecycle recording of the execution environment to the reviewed implementation, together with the authorization record. This addition writes `lifecycle/execution_environment.json` and leaves the scientific computation unchanged.

One detached aggregation container ran with 8 CPU cores, 32 GiB of memory, `nonpreemptible=True`, a timeout of 1,800 seconds and zero automatic retries. It launched zero statistical workers. The aggregation state records `statistical_workers_launched: 0` and `automatic_retry: false`.

Four local launch commands failed before any remote application was created. Three stopped during import because the local environment lacked `modal`, `numpy` or `torch`. The fourth was refused by the authorization check because the local command did not set `IPR03_R5_9_AGGREGATION_EXECUTE` and `IPR03_R5_9_AGGREGATION_INVOCATION`. None of these attempts created a reservation or a remote application. The successful launch then set those invocation variables. The attempts are listed in `execution_identity.json`.

## Execution environment

The container recorded its environment in `lifecycle/execution_environment.json` before aggregation began.

| Item | Recorded value |
| --- | --- |
| CPU architecture | `x86_64` |
| Platform | `Linux-4.19.0-gvisor-x86_64-with-glibc2.36` |
| Python | 3.12.10 |
| NumPy | 2.5.5 |
| BLAS | SciPy OpenBLAS 0.3.34.237.2 |
| OpenBLAS configuration | `OpenBLAS 0.3.34.237.2 USE64BITINT DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=64` |
| LAPACK | SciPy OpenBLAS 0.3.34.237.2 |
| NumPy SIMD extensions found | `X86_V3`, `X86_V4`, `AVX512_ICL` |
| scikit-learn | 1.6.1 |
| SciPy | 1.18.1 |
| PyTorch | 2.6.0+cpu |
| BLAS thread settings | `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8` |
| Modal region | `us-central` |

The CPU flags recorded in `/proc/cpuinfo` include AMD-specific flags such as `svm`, `sse4a` and `ibs`. The CPU model name is recorded as `unknown`.

## Preservation

| Check | Result |
| --- | --- |
| R5.8 remote source files verified against the preserved manifest after execution | 984 of 984 |
| R5.9 archive under `lifecycle/preserved_r5_8` | 984 of 984 |
| Git-ignored `.npy` files included | 106 |
| Durable result directories in the source | 106 |
| Durable result directories in the R5.9 output | 106 |
| Statistical units | 105 |
| Logistic-probe supplement | verified |
| Scientific input files differing from the archive | 0 |
| Statistical units requiring recomputation | 0 |

The verification is recorded in `execution_verification.json`.

## Routing-integrity preflight

The preflight passed with `ok: true` and no problems.

| Check | Result |
| --- | --- |
| Compared selection fields | 23, all matched |
| Reproduced direction SHA-256 | `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b`, matching the frozen direction |
| Frozen expert-selection file SHA-256 | `1ec48d7d197bde2180c333421f8c1dee60c61e821d7e475e5f52f7428a6f6e7b`, unchanged |
| Frozen local audit file SHA-256 | `4c37192a4c2397363e29258fda4b8bb24e4f312b71b3feb2d1eb671741c20316` |
| Retrospective routing hashes matching the frozen audit | 120 of 120 |
| Existing routing traces unchanged | true |

The lifecycle preflight record and the scientific preflight record are identical.

## Scientific artifact seal

| Check | Result |
| --- | --- |
| Aggregation state | `completed` |
| Function call | successful return |
| Seal verification | verified |
| Files covered by the seal | 537 |
| Statistical units | 105 |
| Genuine residualized logistic probes | 105 |
| Probe method | `nested_tfidf_pc_activation_residualized_logistic_probe` for all 105 |
| Scientific binding | `c1b8d49925077d322a493011fd3ec882942ceae8946135c956278722ecf580f0` |
| Accepted R5.4 unit SHA-256 | `a142f1fd6d67258b95cafc836b6c3b5a0da88f1282cc70445ff74e008a9e6a1a`, unchanged |
| Direction exports | 105 |
| Artifact lock SHA-256 | `4a62635aaf9dede5cb4091a09f680a7c22120be619b6b06f8c32627425bee5fa` |

## Final direction exports compared with archived partial outputs

Of the 214 direction-export files, 210 are byte-identical to the archived R5.8 partial outputs. The same four files differ as in the local pre-launch comparison:

| File | Archived R5.8 SHA-256 | Final R5.9 SHA-256 |
| --- | --- | --- |
| `desperation_orthogonal_to_relaxation.npy` | `70db4e1785488e0e2eb77c51d0ef24b873dc314c5db4cb32a6473d4597ec8a01` | `cf27aba24b1453b3b63832e214918014a79967b68ad2b265c585fe5ddbc899e5` |
| `directions_index.json` | `7f83bf505428f5e0d673b46d19ac1040cdc12d5e1c3d23903b36c07093204fab` | `e8507398d5dff89d6a884141a3d3639c47e9532a4e4de75bce5d77a7bd20d094` |
| `lexical_desperation.json` | `71f81116943f5818cc9b0d059d46c1a755cb66c858e62c9d332118d018d31f29` | `17afd9b4d4bef008c39326eedb4d1debd2aeb2401fb47a2cfc13502a77308451` |
| `lexical_relaxation.json` | `81426a4eee337fb04241d2f255b5366a582648f381799901fff1e8e898ec8f5e` | `9241f559922282e0a505192581a9068eb781470e173bfcfa2ab8ca6cbdaab9d9` |

The final files also differ from the local macOS arm64, Linux x86_64 and Linux arm64 diagnostic aggregations.

### Orthogonal direction

`desperation_orthogonal_to_relaxation.npy` differs in 1,070 of 1,536 coordinates. Every differing coordinate differs by one unit in the last place. The maximum absolute difference is 1.3877787807814457e-17, the L2 difference is 1.2987652857545073e-16, and the cosine similarity is 1.0000000000000002. No coordinate changes sign. The coordinate ratio of the final vector to the archived vector is either `0x1.0000000000000p+0` or `0x1.0000000000001p+0`.

The implementation computes this vector as the desperation direction with its projection on the relaxation direction removed, and normalizes it with `float(np.linalg.norm(orth))` in `src/routerinterp/representations/ipr03_r2/nine_contrast.py`.

### Lexical directions

| Measure | `lexical_desperation.json` | `lexical_relaxation.json` |
| --- | ---: | ---: |
| Lexical directions | 32 | 32 |
| Identical direction hashes | 17 | 19 |
| Differing direction hashes | 15 | 13 |
| Differing direction coordinates | 6,885 | 7,512 |
| Maximum absolute coordinate difference | 2.7755575615628914e-17 | 2.7755575615628914e-17 |
| Minimum cosine similarity | 0.9999999999999998 | 0.9999999999999998 |
| Nonzero support identical | yes | yes |
| Direction order identical | yes | yes |
| Differing held-out lexical predictability values | 26 | 27 |
| Differing lexical predictability proxy values | 8 | 7 |
| Maximum absolute difference of numeric fields | 1.6653345369377348e-16 | 1.6653345369377348e-16 |

Each differing lexical direction is proportional to its archived counterpart to within a few units in the last place of the coordinate ratio. The lexical implementation normalizes directions with `float(np.linalg.norm(direction))` through `unit_difference_of_means`.

### Direction index

`directions_index.json` differs in six values: the two lexical ensemble hashes, the orthogonal target hash, two minimum held-out lexical predictability values and one median pairwise cosine. These values summarize the three differing files above.

### Assessment

The coordinate differences are at the scale of floating-point rounding, and the differing direction vectors are proportional to the archived vectors. The implementation paths that produce these exports normalize with `numpy.linalg.norm`, which depends on the linked BLAS. The comparison is consistent with numerical differences in normalization and dot-product reductions.

The exact numerical cause of the final differences has not been reproduced. The remote container ran on x86_64 with SciPy OpenBLAS using the SkylakeX kernel, and its outputs differ from the local Linux x86_64 diagnostic aggregation that reported the same OpenBLAS kernel. The cause of the lexical predictability differences also remains unresolved.

The artifact lock includes the lexical ensemble hashes and the orthogonal target hash:

| Item | Final R5.9 value |
| --- | --- |
| Desperation lexical ensemble SHA-256 | `495483314ea54073b70a6e7f618a4e320d2df62f060a707ae8319d3656db10b6` |
| Relaxation lexical ensemble SHA-256 | `e599dc39dc526ee0e46411dafb6d0b0447112936e6d4b3b640f4d749aefba19e` |
| Orthogonal target SHA-256 | `951a3106ef14905bd3eef9b1e5d1b44966a2f7c1d07511ff8e83954e3bdb938e` |

The archived R5.8 partial index records desperation ensemble `3435c4624f17ce32f69db6372b1aec619f3e12839abca24448c76342facefcdf`, relaxation ensemble `bea16757430f361ee277cdb235e4d5c55659add135ecbcb6743d47450675a53b` and orthogonal target `26eea4054622f85c4706a2590bf2862065020780050d29a46f42d96dfbd614a9`. R5.8 wrote no artifact lock.

The direction lock is therefore not accepted. No normalization code for these exports was changed, no tolerance was introduced, and the archived partial outputs remain unchanged. The comparison is in `final_direction_export_comparison.json`. The pre-launch local investigation is in `prelaunch/direction_export_discrepancies.json`.

## Termination

Application `ap-SelmZlgYHtoA4TazpEEeM2` is recorded as stopped at 2026-12-22 11:11:42 CST with 0 tasks. The active container list was empty after execution, and no other application was running. The termination record is `lifecycle/IPR-03-R5_6-production/IPR-03-R5_9-production-1/termination.json`.

## Expenditure

| Item | Amount |
| --- | ---: |
| R5.9 reservation | $0.949536 |
| Modal billed CPU | $0.06243593 |
| Modal billed memory | $0.04223995 |
| R5.9 settled expenditure | $0.10467588 |
| Unused reservation released | $0.84486012 |
| R5.5 through R5.9 combined expenditure | $7.95999593 |
| Original cumulative ceiling | $15.00 |
| Project ledger consumed total after reconciliation | $37.69384748 |
| Project ledger reserved amount after reconciliation | $0.00 |
| Stage ledger committed total after reconciliation | $8.07897751 |

Reconciliation uses the Modal billing report for the application, retrieved at 11:13:28 CST. The billed amount was unchanged at 11:13:46 CST. Both ledgers record R5.9 as settled at $0.10467588, and the reservation is released. The records are in `ledger/`.

## Authorization

`AGGREGATION_AUTHORIZED` and `AGGREGATION_PAID_EXECUTION_AUTHORIZED` are disabled. `OWNER_LAUNCH_AUTHORIZATION_RECORDED` remains true as the historical record of the owner's authorization. A further invocation requires new authorization. The disabled state is recorded in `authorization_after_execution.json`.

## Stored artifacts

The repository ignores `*.npy` files. The retrieved direction arrays, including those in the preserved R5.8 archive, remain in the local retrieved output and on the Modal volume. Their hashes are recorded in `artifact_hashes.json`.

No statistical recomputation, additional worker, automatic retry, GPU execution, benchmark, sealed-test access or T013 work occurred.
