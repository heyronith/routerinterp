# IPR-03-R4.2-B — Authorized Hardware Benchmark Execution

- Baseline: `0cd89763a1bef56719d27e1692a3270bbba86ac0`
- Execution SHA: `1b1326f2e1415e488c6901afc13dc0ac6260e5c1`
- Authorization CI: https://github.com/heyronith/routerinterp/actions/runs/50661857368, success at the execution SHA
- Owner-authorized expenditure ceiling: **$2.75**
- Measured expenditure: **$0.18787235**
- CPU benchmark workload: **completed**
- GPU benchmark workload: **failed**
- Benchmark authorization after execution: **disabled**
- IPR-03 gate: **NOT CLEARED**
- Production analysis: **not run**
- T013: **not started**
- Sealed-test data: **not accessed**

## Execution

The benchmark-only authorization was committed at `1b1326f2e1415e488c6901afc13dc0ac6260e5c1`. `PAID_EXECUTION_AUTHORIZED` and `HARDWARE_BENCHMARK_AUTHORIZED` were enabled. `CPU_ANALYSIS_AUTHORIZED` and `GPU_ENGINEERING_AUTHORIZED` remained false. CI succeeded at that SHA before either benchmark was launched.

The CPU benchmark ran first. Its workload completed. The worker-generated artifact seal verified inside the downloaded output directory, the run identity matched, termination was verified, and measured billing was obtained from the Modal billing report. The GPU benchmark was then launched once. It failed during the first Path-C A–D pack. No benchmark was retried.

After execution, benchmark authorization was disabled in source.

| Benchmark | Run ID | Modal app ID | Function call ID | App state | Workload |
| --- | --- | --- | --- | --- | --- |
| CPU | `IPR-03-R4.2-cpu-benchmark` | `ap-StfgQIFTrtdyrzpnIhmcpm` | `fc-01MAAB299PBN7JV8JRVZKFMXET` | stopped, verified | completed |
| GPU | `IPR-03-R4.2-gpu-benchmark` | `ap-j3ngdiNX1tuhxjvfs7VYLI` | `fc-01MAABWXB1TFDYK2PG7VV28RNN` | stopped, verified | failed |

## Artifact paths

Volume `routerinterp-models`:

- `ipr03_r4_2/cpu_benchmark/IPR-03-R4_2-cpu-benchmark-80b31767ed7a`: `benchmark.json`, `runtime_inventory.json`, `artifact_seal.json`
- `ipr03_r4_2/gpu_benchmark/IPR-03-R4_2-gpu-benchmark-40218bba02d9`: `failure.json`, `artifact_seal.json`

Retrieved copies and lifecycle records:

- `execution_records/ipr_03_r4_2/lifecycle/cpu/IPR-03-R4.2-cpu-benchmark/`
- `execution_records/ipr_03_r4_2/lifecycle/gpu/IPR-03-R4.2-gpu-benchmark/`

The CPU result records execution SHA `1b1326f2e1415e488c6901afc13dc0ac6260e5c1`, run ID `IPR-03-R4.2-cpu-benchmark`, and output path `ipr03_r4_2/cpu_benchmark/IPR-03-R4_2-cpu-benchmark-80b31767ed7a`. Its runtime inventory verified 840 discovery evidence files without a Git checkout.

## CPU measurements

The workload used all 840 authenticated discovery records at dimension 1536.

- Input loading: 2.668 seconds.
- Complete nested contrast `fear_versus_other_affect` at iteration 0, with bootstrap count 32 and 2 permutations: 529.816 seconds. The unit completed and was scientifically eligible.
- Four nested logistic units, iterations 0 through 3:

| Workers | Wall seconds | Units per second | Measured speedup | Process-pool startup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 126.208 | 0.03169 | 1.000 | 0 |
| 2 | 70.854 | 0.05645 | 1.781 | 0.217 s |
| 4 | 54.586 | 0.07328 | 2.312 | 0.194 s |

With 4 workers, each nested logistic unit took about 54 seconds, compared with about 30 to 34 seconds for the serial units. Throughput increased, while per-unit time increased under concurrent execution.

Memory:

- Parent process peak RSS: 2,151,665,664 bytes, about 2.004 GiB.
- Largest child process peak RSS: 1,307,844,608 bytes, about 1.218 GiB. This is the maximum among child processes, not their sum.
- Current RSS was not recorded because `psutil` was unavailable in the remote image.

Startup:

- CPU image builds recorded in the app log took 10.60, 42.38 and 2.13 seconds.
- The app was created at 18:21:45 UTC and stopped at 18:36:01 UTC.
- The expenditure monitor recorded 790.6 seconds of elapsed monitoring.

## GPU failure

The GPU worker failed with `NumericalPolicyMismatchError: provenance.checkpoint_id must be a non-empty string`.

The traceback reaches `run_causal_condition`, then `assert_causal_runtime_policy` and `assert_checkpoint_provenance`. The failure occurred on the first A–D pack, before any sequence-length timing was recorded. The worker wrote and sealed `failure.json`.

No GPU forward times, GPU memory consumption, or model-loading time were produced. The GPU app was created at 18:37:11 UTC and stopped at 18:38:06 UTC. Termination was verified. GPU image builds recorded in the app log took 1.92 and 2.52 seconds.

## Expenditure

Measured costs come from `modal billing report --for today --resolution h --show-resources --json`, queried at 18:40:07 UTC. A recheck at 18:41:01 UTC returned the same amounts. The elapsed-time expenditure monitors estimated $0.139011 for CPU and $0.028498 for GPU; those estimates are not the measured billing amounts entered in the ledger. Neither monitor recorded a ceiling trip.

| Benchmark | Measured cost | Reservation | Resources |
| --- | ---: | ---: | --- |
| CPU | $0.15853728 | $1.00 | CPU $0.10245404, memory $0.05607553, network egress $0.00000771 |
| GPU | $0.02933507 | $1.75 | L40S $0.02277496, memory $0.00439477, CPU $0.00216534 |
| Combined | $0.18787235 | $2.75 | Within the authorized ceiling |

An earlier CPU billing query at 18:36:50 UTC returned $0.15467314. The later value, $0.15853728, is the amount entered in the ledger.

Both measured costs were recorded in `results/budget_ledger.json`, and both reservations were released. The ledger now has no outstanding reservations. Its consumed total is $29.55472355. Snapshots are in `execution_records/ipr_03_r4_2_b/ledger/`.

## Lifecycle findings

Both lifecycle summaries report `lifecycle_complete: false`. The original failure records are preserved.

1. **Artifact retrieval layout.** `modal volume get` placed each remote output directory inside `retrieved/<directory-name>/`. The lifecycle seal check looked for `artifact_seal.json` directly under `retrieved/`, and reported that the seal was missing. Checking the nested directories verifies both worker seals: the CPU seal covers `benchmark.json` and `runtime_inventory.json`, and the GPU seal covers `failure.json`.
2. **Lifecycle billing lookup.** `measure_app_billing` reported no billing rows for either app ID. The Modal CLI hourly report with resource breakdown returned rows for both app IDs, and those rows are the measured costs above.
3. **Detached app shutdown messages.** Both launch logs contain Modal asynchronous-generator shutdown errors after the lifecycle finished. Both apps were verified stopped.
4. **Deprecation warning.** Both launch logs record that Modal's `max_inputs` parameter is deprecated in favor of `single_use_containers=True`.
5. **Local test suite.** The local suite finished with exit code 0: 1,014 tests passed and 3 were skipped. The suite rewrote historical records under `execution_records/t005s2b_r2/` and `execution_records/t012/`; those files were restored to their committed contents and are excluded from this evidence commit. Ruff reported no lint errors.

The remote worker functions were configured with a timeout of 1,800 seconds, one container, and zero retries. The expenditure monitors recorded a hard runtime limit of 2,100 seconds, which equals the worker timeout plus the 300-second polling allowance. Both runs ended well within 1,800 seconds.

## Production cost projection

The CPU benchmark measured one complete nested contrast using bootstrap count 32 and 2 permutations. Production analysis uses 15 contrasts across 7 iterations, with bootstrap count 2000 and 200 permutations. The measured parallel speedups apply to four nested logistic units, and they do not establish the speedup of the complete production analysis.

These reduced statistical counts and partial parallel-workload speedups are not extrapolated into a full production performance or cost estimate. The observed CPU benchmark cost was $0.15853728 for this bounded workload.

The GPU benchmark failed before measuring forward times, so it provides no basis for a revised GPU production cost projection.

## Unresolved findings

- GPU benchmark failed because checkpoint provenance lacked a non-empty `checkpoint_id`.
- Lifecycle retrieval did not locate the worker seal in the nested download directory.
- Lifecycle billing lookup did not find the billing rows returned by the Modal CLI report.
- The four production blockers in `execution_records/ipr_03_r4_2/outstanding_blockers.json` remain unresolved:
  - Complete CPU chunk aggregation before final artifact locking.
  - Authenticate GPU engineering inputs.
  - Compute natural routing shifts from actual matched pairs at the locked iteration and token position.
  - Verify coverage and integrity of available T012 routing traces.
