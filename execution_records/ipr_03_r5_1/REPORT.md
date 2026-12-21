# IPR-03-R5.1 — Targeted Production Corrections

Baseline: `da33fdaf136a7df60c95dd2b3c9a5de18fed52c5`.

Preparation expenditure: $0. Paid execution authorization remains disabled.
The budget ledger remains at consumed total $29.60358935 with no reservations.
No benchmark was repeated. T013, sealed-test access and IPR-03 clearance were not performed.

## 1. Discovery-only engineering expert selection

Implementation: `src/routerinterp/representations/ipr03_r5/expert_selection.py`.
Frozen evidence: `execution_records/ipr_03_r5_1/engineering_expert_selection.json`.

- Eight independent evaluation prompts are reserved before selection, from discovery records outside the routing-trace set. They have distinct topics and token sequences and are distributed across discovery categories.
- Engineering intervention iteration is fixed at 0. Routing labels are measured at iteration 1, layers 8–10, at the last story token. An expert counts as routed when it is selected in at least one of those layers.
- All 25 experts are evaluated on the 120 authenticated T012 discovery traces.
- Eligibility requires at least 20 routed and 20 unrouted records, with each group spanning at least five topics.
- The eligible expert with the largest minimum class support is selected. Ties use the lowest expert ID.
- Eligible experts and minimum class support: 2 (45), 4 (60), 12 (49), 16 (54), 20 (21), 22 (29).
- Selected expert: **4**, with 60 routed and 60 unrouted records and 15 topics in each group.
- Selection SHA-256: `1ed52f5c22136d9635b2ba2b9dcc2b9e904d8c04b7b14208dfe1b0d02d6234ff`.
- Direction SHA-256: `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b`. The direction uses activations at intervention iteration 0.
- Trace hashes are labeled as retrospective audit hashes.

Production authentication recomputes the selection and refuses a result that differs from the frozen evidence. Caller-supplied target experts and evaluation prompts that differ from the reserved prompts are refused. If no expert is eligible, selection refuses execution.

The GPU production worker sets `model.target_expert` to the selected expert and fixes intervention iteration 0. It checks that the recomputed direction matches the frozen direction and writes the selection evidence into the output. Completed A–D archives record the target expert and intervention iteration, and the worker refuses archives that use another expert or iteration.

## 2. Cost models and calibration

- GPU engineering cost uses the accepted GPU benchmark: model load 44.428648441 s and the slowest measured rate, 0.762186345 s per forward. For 3,168 condition forwards, the projection is 2,753.81 s and $1.9606 across two invocations. The earlier 8.0 s per forward prior is no longer used by the worker or the GPU estimate.
- CPU production cost uses component rates for the fixed component, bootstrap replicates and permutations. The complete benchmark duration of 529.816062352 s is recorded as a complete-unit duration at 32 bootstrap replicates and 2 permutations. It is not used as a permutation rate.
- Caller-supplied CPU timing rates are refused in production.
- Component rates require the bounded production-statistics calibration. Until its result exists, the CPU estimate reports `pending_production_statistics_calibration`, and production CPU analysis refuses execution.
- Calibration plan: `execution_records/ipr_03_r5_1/production_statistics_calibration_plan.json`. It times four component settings, checkpoints each component, supports resume, has a 1,800-second limit and a $0.50 ceiling, and requires separate authorization.

## 3. Stage resources, budgets, checkpoints and identity

| Stage | Worker limit | Stage ceiling | Default invocation reservation |
| --- | ---: | ---: | ---: |
| CPU statistical analysis | 7,200 s | $25.00 | $0.32 |
| GPU engineering validation | 3,600 s | $2.95 | $1.23 |
| Routing trace audit | 1,800 s | $0.63 | $0.63 |
| Production-statistics calibration | 1,800 s | $0.50 | $0.316512 |
| Targeted routing re-extraction | 1,900 s | $1.39 | $1.352724 |

- Each invocation is reserved against the cumulative stage ceiling before launch. A reservation that would exceed the ceiling is refused. Settled costs replace reservations through `--settle` after stable billing settlement.
- Campaign output uses `ipr03_r5_1/{stage}/{campaign_id}`. Invocations within one campaign share that directory and its checkpoints. Each invocation is recorded separately under `invocations/`.
- Checkpoints are bound to the campaign identity and scientific inputs. A resume from another campaign is refused. Existing checkpoints require resume authorization, except continuation by a different assigned GPU chunk.
- Checkpoints and partial outputs are committed to the Modal volume after writes, and the volume is reloaded before resume.
- Partial GPU and CPU outputs are sealed. Final completion removes the partial progress record.
- Retrieval verifies the campaign identity, the invocation record, the output path and the artifact seal, and lists the retrieved artifacts.

The cumulative stage ledger is stored locally under `execution_records/ipr_03_r5_1/stage_budgets/`. It is shared by launches made from the same checkout.

## 4. Routing audit and targeted re-extraction

The routing audit uses a 1,800-second worker limit and a $0.63 ceiling. Its intervention iteration is fixed at 0. The local audit entry point wrote `execution_records/ipr_03_r5_1/acceptance/routing_audit_local/`, including the selected expert evidence.

Targeted re-extraction: `src/routerinterp/representations/ipr03_r5/reextraction.py`.

- Targets are the 600 natural-contrast discovery records absent from the T012 manifest: anxiety 120, fear 120, and 90 each from calmness, desperation, frustration and relaxation.
- Output is written to a separate directory. Existing T012 traces are not modified.
- Each extracted activation must match the activation hash reconstructed from committed discovery evidence.
- Re-extraction records routing hashes at extraction time.
- Manifest integration combines existing and re-extracted traces in a new directory. Existing traces retain the label `retrospective_audit_hash`; re-extracted traces carry `recorded_at_reextraction_time`.
- Natural contrasts read the integrated manifest when it is present and verify its binding to the committed manifest.
- Re-extraction requires separate authorization and is refused by default.

## 5. P2-F1/P2-F2 workload and paired inference

Production requires exactly 792 engineering packs and 3,168 condition forwards, 8 prompts, the 3-dose grid from 0.25 to 2.0, and 32 isotropic controls per prompt. Archives must contain A–D conditions and masses, and P2-F2 realizations must be accepted. Caller-supplied counts below these requirements, changed dose grids and changed control seeds are refused.

Paired inference uses prompts as the unit. Each prompt's treatment effect is compared with the mean of that prompt's controls. The interval uses the Student-t critical value with prompt degrees of freedom, and the result records the two-sided p-value. Paired rows carry token-sequence hashes.

## Acceptance evidence

- `execution_records/ipr_03_r5_1/acceptance/pytest_acceptance.txt` and `pytest_acceptance.xml`: 38 passed.
- `execution_records/ipr_03_r5_1/acceptance/pytest_full.txt`: full suite, 1,076 passed and 3 skipped.
- `execution_records/ipr_03_r5_1/acceptance/production_gpu_entry_point.json`: production GPU worker branch with a miniature Path-C adapter.
- `execution_records/ipr_03_r5_1/acceptance/routing_audit_local/`: local routing audit entry point.
- `execution_records/ipr_03_r5_1/acceptance/refusal_*.txt`: unauthorized launch refusals for all five stages.
- `execution_records/ipr_03_r5_1/acceptance/stage_entrypoint_description.json`.
- Tests: `tests/test_ipr03_r5_1_corrections.py`, `tests/test_ipr03_r5_integration.py`.

## GitHub CI correction

The first R5.1 CI run, [50728905763](https://github.com/heyronith/routerinterp/actions/runs/50728905763), failed one test because `results/budget_ledger.json` is excluded from version control and is absent in CI. The test now checks the ledger when it is present.

The next run, [50728923469](https://github.com/heyronith/routerinterp/actions/runs/50728923469), was cancelled when the job reached its 30-minute limit. The preceding successful baseline run used about 25 minutes for pytest. The CI job limit is now 60 minutes.

The rerun of the R5.1 tests after this correction is recorded in `execution_records/ipr_03_r5_1/acceptance/pytest_r5_1_after_ci_fix.xml`.

## Unresolved findings

1. The routing audit has not run on the Modal volume. It awaits authorization.
2. Production-statistics calibration has not run. Production CPU duration remains unestimated until that calibration is authorized and completed.
3. The 600 natural-contrast records still lack routing traces. Targeted re-extraction awaits separate authorization.
4. The local production-path GPU check used a miniature Huginn model with dimension 1536 and 25 experts. It confirmed that expert 4 and intervention iteration 0 reached the adapter. The miniature model then stopped at the P2-F2 realization check for dose 0.25: ratio 1.0705, cosine 0.9361. Complete A–D execution on the pretrained model has not been observed.
5. Tests that read the downloaded T012 traces skip when those traces are unavailable, including in GitHub CI. The frozen selection evidence is checked in CI.
6. IPR-03 remains uncleared.
