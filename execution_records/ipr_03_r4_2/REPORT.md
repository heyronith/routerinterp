# IPR-03-R4.2 — Bounded Benchmark Readiness

- Baseline: `bb0deda2f8c2136d96ff3397d04840ae884208fa`
- Preparation budget: **$0**
- Preparation expenditure: **$0**
- Paid benchmark execution: **not run**
- IPR-03 gate: **NOT CLEARED**
- T013: **not started**
- Sealed-test data: **not accessed**

R4.1 instrumentation improvements are preserved. Historical evidence remains in `execution_records/ipr_03_r4/` and `execution_records/ipr_03_r4_1/`.

## Benchmark launch configuration

Both benchmark launchers use `ProductionModalBackend` with a configured spawn function by default.

- `modal_jobs/ipr03_r4_cpu_benchmark.py` registers `run_cpu_benchmark_remote` through `_spawn_registered`.
- `modal_jobs/ipr03_r4_gpu_benchmark.py` registers `run_gpu_benchmark_remote` through `_spawn_registered`.
- The CPU image is Debian slim with Python 3.12, NumPy 2.5.5, scikit-learn 1.6.1 and CPU Torch 2.6.0.
- The GPU image is the pinned Path-C image `PINNED_PATH_C_IMAGE_ID`, with current source attached.
- Both functions receive the paid-execution and benchmark authorization environment variables, one container, zero retries, single-use containers and a 1800-second timeout.
- Outputs are written to unique persistent volume paths `ipr03_r4_2/{cpu,gpu}_benchmark/{run_id}-{run_id_hash}`. A path that already contains files is refused.
- If spawning fails after the detached app has opened, the spawn function stops that app and verifies termination.
- `tests/test_ipr03_r42_benchmark.py` launches the default production configuration for both benchmarks against mocked Modal SDK objects. It does not inject a separate backend.

## Remote runtime contents

The images include project source, `modal_jobs`, `configs`, `pyproject.toml`, the committed T010-B-R1 discovery extraction records, the T012 routing manifest, and two benchmark inputs:

- `execution_records/ipr_03_r4_2/inputs/discovery_texts.json`, SHA-256 `267ac52c165c1f21db035f161888e2b1cdb9af585fe29ba1584b83fdeaf8aa9a`. It contains the 840 discovery texts copied from the local development file `data/prepared/development/records.jsonl`, which is gitignored. Validation records are excluded. Each text is checked against the committed `text_sha256`.
- `execution_records/ipr_03_r4_2/inputs/committed_evidence_manifest.json`, SHA-256 `f00ebd26aac7a5b66b3a67dd682d9931f9206139cad2c2fe99db13beb17f5fbf`. It lists the SHA-256 of each of the 840 Git-tracked discovery evidence files.

The remote worker checks source files, dependencies and these inputs without a Git checkout. Evidence files are compared with the pinned manifest, and stored activation values are compared with their recorded activation hashes. The GPU image places source at both `/root/routerinterp` and `/root/src`, so the inventory paths under `/root/src/routerinterp` are present. Tests copy the declared image contents into a directory without `.git`, set `ROUTERINTERP_ROOT` to that directory, disable `PATH`, and authenticate all 840 records there. The GPU worker resolves the pinned model artifact on the mounted volume and loads it through `load_verified_path_c_engineering_model`.

## Lifecycle controls

| Benchmark | Reservation | Resource limits | Conservative estimate at the limit |
| --- | ---: | --- | ---: |
| CPU | $1.00 | 8 CPU cores, 32 GiB memory, timeout 1800 s, 1 container, 0 retries | $0.501 |
| GPU | $1.75 | L40S GPU, 4 CPU cores, 48 GiB memory, timeout 1800 s, 1 container, 0 retries | $1.672 |
| Combined | $2.75 | Within the $3.00 hardware-benchmark envelope | $2.173 |

The estimates use `configs/compute.toml` pricing and include the configured startup overhead, scaledown window, storage and network allowance.

- Reservations are recorded in the T011-R2 ledger under the benchmark run ID.
- Active expenditure monitoring accrues elapsed-time cost at $0.633 per hour for the CPU benchmark and $2.563 per hour for the GPU benchmark.
- Reaching the reservation, an expenditure watchdog trip, or the hard runtime limit stops the app, and the lifecycle is recorded as failed.
- Launch, polling and monitoring failures attempt termination and archive failure evidence.
- Measured Modal billing is reconciled with the reservation in `billing_reconciliation.json`. A measured cost above the reservation leaves the lifecycle incomplete.
- Retrieved outputs are checked against the worker-generated `artifact_seal.json`, including missing, changed and extra files.

## Workloads

The CPU benchmark uses all 840 authenticated discovery records at dimension 1536.

- It runs one complete nested contrast, `fear_versus_other_affect` at iteration 0, with bootstrap count 32 and 2 permutations. This includes nested logistic fitting, TF-IDF, bag-of-words, the residualized direction, paired bootstrap, permutations and length sensitivity. The production analysis retains its locked bootstrap count of 2000 and at least 200 permutations.
- Parallel throughput uses four independent nested logistic computations at iterations 0, 1, 2 and 3, each on the authenticated 840 × 1536 activation matrix. They run with 1, 2 and 4 process workers.
- Input-loading time and process-pool startup time are recorded. Speedup is measured against the serial run, and `linear_scaling_assumed` is false.

A local CPU check of this workload completed successfully in 829.6 seconds on the development machine. The complete nested contrast took 532.3 seconds. Four nested logistic units took 108.5 seconds with 1 worker, 103.1 seconds with 2 workers and 81.3 seconds with 4 workers, giving measured speedups of 1.05 and 1.33. Process-pool startup took 1.8 and 1.4 seconds. These local timings are recorded in `local_cpu_workload_check.json`. They are not target-hardware benchmark results.

The GPU benchmark runs Path-C A–D packs on authenticated discovery token sequences of lengths 127, 173 and 202, which are the minimum, median and maximum discovery sequence lengths. Each length uses a discovery sequence of exactly that length. Model-loading overhead is recorded, and the token policy is `last_story_token`.

## Launch commands

These commands remain refused while the benchmark authorization flags in source are disabled.

CPU:

```
IPR03_R4_PAID_EXECUTE=1 IPR03_R4_BENCHMARK_EXECUTE=1 .venv/bin/python -c 'from modal_jobs.ipr03_r4_cpu_benchmark import launch_detached_cpu_benchmark; print(launch_detached_cpu_benchmark({"run_id": "IPR-03-R4.2-cpu-benchmark"}))'
```

GPU:

```
IPR03_R4_PAID_EXECUTE=1 IPR03_R4_BENCHMARK_EXECUTE=1 .venv/bin/python -c 'from modal_jobs.ipr03_r4_gpu_benchmark import launch_detached_gpu_benchmark; print(launch_detached_gpu_benchmark({"run_id": "IPR-03-R4.2-gpu-benchmark"}))'
```

## Expected artifacts

Each benchmark output directory on the `routerinterp-models` volume contains `benchmark.json`, `runtime_inventory.json` and `artifact_seal.json`.

The local lifecycle directory, `execution_records/ipr_03_r4_2/lifecycle/{cpu,gpu}/{run_id}`, contains `reservation.json`, `launch.json`, `monitor.json`, `expenditure_monitor.json`, `stop_and_verify.json`, `billing.json`, `billing_reconciliation.json`, `retrieve.json`, `artifact_hashes.json`, `lifecycle_summary.json` and the retrieved output directory.

## Outstanding production blockers

See `outstanding_blockers.json`. All four remain unresolved:

- Complete CPU chunk aggregation before final artifact locking.
- Authenticate GPU engineering inputs.
- Compute natural routing shifts from actual matched pairs at the locked iteration and token position.
- Verify coverage and integrity of available T012 routing traces.
