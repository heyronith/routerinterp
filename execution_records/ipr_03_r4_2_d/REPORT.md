# IPR-03-R4.2-D — GPU Benchmark Retry

- Baseline: `bcd6f38266dd1674f0d69b50621aa003672a1e57`
- Execution SHA: `0d0f8e62bdec344c3f7c70743e8a0de74d41a9eb`
- Authorization CI: https://github.com/heyronith/routerinterp/actions/runs/50670322375, success at the execution SHA before launch
- Run ID: `IPR-03-R4.2-C-gpu-benchmark-retry`
- Modal app ID: `ap-89RL9mCVCrm0tkmd1Y2o2j`
- Function call ID: `fc-01MAAFEDNZVM2X3BVK9KNWRH3J`
- Owner-authorized ceiling: **$1.75**
- Stable measured expenditure: **$0.04886580**
- GPU benchmark workload: **completed**
- Lifecycle: **complete**
- Launches: **1**
- Benchmark authorization after execution: **disabled**
- CPU benchmark: **not rerun**
- IPR-03 gate: **NOT CLEARED**
- Production analysis: **not run**
- T013: **not started**
- Sealed-test data: **not accessed**

## Execution

Benchmark-only authorization was committed at `0d0f8e62bdec344c3f7c70743e8a0de74d41a9eb`. Production CPU analysis and GPU engineering authorization remained disabled. CI succeeded at that SHA before the GPU retry was launched.

The prepared GPU retry was launched once. The launcher exited with code 0, and its standard error was empty. The lifecycle reported completion, verified termination, verified billing, and verified retrieval.

The app was created at 19:39:10 UTC and stopped at 19:40:29.930904 UTC. Termination was verified with state `STOPPED`.

After execution, benchmark authorization was disabled.

## Artifacts

Remote output on volume `routerinterp-models`:

- `ipr03_r4_2/gpu_benchmark/IPR-03-R4_2-C-gpu-benchmark-retry-35ba8b98a3a1/`

Retrieved output and lifecycle records:

- `execution_records/ipr_03_r4_2_c/lifecycle/gpu/IPR-03-R4.2-C-gpu-benchmark-retry/`
- `execution_records/ipr_03_r4_2_c/lifecycle/gpu/IPR-03-R4.2-C-gpu-benchmark-retry/retrieved/IPR-03-R4_2-C-gpu-benchmark-retry-35ba8b98a3a1/`

The retrieved files are `benchmark.json`, `runtime_inventory.json`, and `artifact_seal.json`. Retrieval resolved the nested download directory uniquely. The worker seal verified both result files.

Run identity matched: run ID `IPR-03-R4.2-C-gpu-benchmark-retry`, output path `ipr03_r4_2/gpu_benchmark/IPR-03-R4_2-C-gpu-benchmark-retry-35ba8b98a3a1`, and execution SHA `0d0f8e62bdec344c3f7c70743e8a0de74d41a9eb`.

The runtime inventory passed and authenticated 840 discovery evidence files without Git.

The earlier failed GPU output at `ipr03_r4_2/gpu_benchmark/IPR-03-R4_2-gpu-benchmark-40218bba02d9` remains on the volume. Previously committed evidence is unchanged.

## Checkpoint provenance

| Field | Recorded value |
| --- | --- |
| Checkpoint ID | `checkpoint_0119210` |
| Hub revision | `f1321d5272a11348d5093ad7ab1d310eb9de2e11` |
| Manifest SHA-256 | `9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421` |
| Binding | `t008_verified_checkpoint_provenance_binding` |
| Validated against pins | true |
| Hub revision source | `t008_pinned_revision_after_manifest_verification` |

The checkpoint ID and manifest SHA were taken from the verified artifact manifest. The model artifact was `/models/moe_huginn/500b`.

## Model loading and GPU measurements

Model-loading overhead was 44.428648441 seconds.

The workload executed 2 A–D packs at each sequence length. Each pack contains 4 condition forwards, so each sequence length executed 8 condition forwards. The total was 24 condition forwards. Every sequence used an authenticated discovery prompt of that exact length and the `last_story_token` policy.

| Sequence length | Packs | A–D forwards | Wall seconds | Seconds per forward |
| ---: | ---: | ---: | ---: | ---: |
| 127 | 2 | 8 | 5.145092 | 0.643136 |
| 173 | 2 | 8 | 5.730840 | 0.716355 |
| 202 | 2 | 8 | 6.097491 | 0.762186 |

GPU memory on NVIDIA L40S:

- Peak CUDA memory allocated: 18,767,813,632 bytes, about 17.479 GiB.
- Peak CUDA memory reserved: 20,057,161,728 bytes, about 18.680 GiB.
- Process peak RSS: 21,650,071,552 bytes, about 20.163 GiB.
- Current RSS was unavailable because `psutil` was absent from the remote image.

GPU image builds recorded in the app log took 2.96 and 1.17 seconds.

## Billing

The lifecycle billing lookup recorded $0.02706930 on its second attempt. Later read-only queries of `modal billing report --for today --resolution h --show-resources --json` showed that amount was incomplete.

| Query time (UTC) | Measured cost |
| --- | ---: |
| Lifecycle lookup | $0.02706930 |
| 19:40:56 | $0.02706930 |
| 19:42:02 | $0.04886580 |
| 19:46:11 | $0.04886580 |
| 19:47:46 | $0.04886580 |
| 19:48:14 | $0.04886580 |

The last four queries agree. The stable cost is $0.04886580: L40S $0.03792825, memory $0.00732065, and CPU $0.00361690.

The ledger records $0.0488658 for `IPR-03-R4.2-C-gpu-benchmark-retry`, and the $1.75 reservation is released. Outstanding reservations are $0. The ledger consumed total is $29.60358935. Snapshots are in `execution_records/ipr_03_r4_2_d/ledger/`.

The lifecycle billing record is preserved unchanged and shows the earlier incomplete amount.

Including the IPR-03-R4.2-B costs of $0.18787235, measured expenditure across the IPR-03-R4.2 benchmark runs is $0.23673815.

## Local verification

After authorization was disabled, the local test suite finished with exit code 0: 1,038 tests passed and 3 were skipped. Ruff reported no lint errors. The suite rewrote historical records under `execution_records/t005s2b_r2/` and `execution_records/t012/`; those files were restored to their committed contents.

## Unresolved findings

- The lifecycle accepted $0.02706930 before billing had settled. The stable amount recorded in the ledger is $0.04886580. Automatic lifecycle billing can therefore record an incomplete cost if it returns as soon as rows first appear.
- The hub revision was bound from the pinned revision after manifest verification, because the remote artifact has no `PROVENANCE.json`.
- Current process RSS was not recorded because the remote image lacks `psutil`.
- These timings cover 2 packs per sequence length on the benchmark workload. They do not establish full production GPU engineering performance or cost.
- Four production blockers in `execution_records/ipr_03_r4_2/outstanding_blockers.json` remain unresolved:
  - Complete CPU chunk aggregation before final artifact locking.
  - Authenticate GPU engineering inputs.
  - Compute natural routing shifts from actual matched pairs at the locked iteration and token position.
  - Verify coverage and integrity of available T012 routing traces.
- IPR-03 remains uncleared.
