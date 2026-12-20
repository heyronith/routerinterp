# IPR-03-R4.2-C — Benchmark Recovery Preparation

- Baseline: `0b91aa6b067ddf77229a36b59b3f5bfae87a4063`
- Preparation budget: **$0**
- Paid execution during preparation: **none**
- CPU benchmark: **measurements accepted; not repeated**
- GPU benchmark retry: **prepared, not executed**
- Paid authorization: **disabled**
- IPR-03 gate: **NOT CLEARED**
- Production analysis: **not run**
- T013: **not started**
- Sealed-test data: **not accessed**

## Corrections

### Checkpoint provenance

`load_verified_path_c_engineering_model` now calls `bind_path_c_checkpoint_provenance`. That function verifies the local checkpoint and reuses `bind_verified_checkpoint_provenance`, the binding that follows T008's verified checkpoint provenance.

- The checkpoint ID is read from `source.checkpoint_id` in the verified artifact manifest.
- The manifest SHA is read from the verified artifact manifest.
- The hub revision is read from `PROVENANCE.json` when the artifact contains that file. The committed metadata fixture contains hub revision `f1321d5272a11348d5093ad7ab1d310eb9de2e11`.
- The remote artifact listing for `moe_huginn/500b` does not include `PROVENANCE.json`. In that case the binding uses the pinned hub revision after manifest verification, as T008 does, and records that source in `provenance_binding`.

Loaded values that disagree with the verified artifact are rejected. The bound checkpoint ID, manifest SHA, and hub revision are checked with `assert_checkpoint_provenance` against the pins. The numerical-policy validation is unchanged. The bound metadata is attached to the model and passed to the Path-C adapter.

### Artifact retrieval

Retrieval accepts the worker seal in the download root or in the nested directory whose name is the final component of the expected remote output path. Exactly one seal location is allowed. A seal in any other nested directory is rejected.

The resolved directory must pass worker-seal verification. Its `benchmark.json` or `failure.json` must carry the launched run ID. A successful result must carry the expected output path. A recorded execution SHA must match the launched SHA when both are present.

The archived CPU and GPU downloads both resolve to their nested directories, verify their worker seals, and match their run identities. Results are in `retrieval_verification.json`.

### Billing lookup

The production benchmark backend queries:

```
modal billing report --for today --resolution h --show-resources --json
```

This is the query that produced the archived successful report `execution_records/ipr_03_r4_2_b/billing_report_today_hourly.json`. Resource rows are deduplicated by object, interval, resource, and environment. Duplicate rows with conflicting costs are rejected. Costs are summed with decimal arithmetic.

The archived fixture and a read-only live query both return:

| Run | App ID | Measured cost |
| --- | --- | ---: |
| `IPR-03-R4.2-cpu-benchmark` | `ap-StfgQIFTrtdyrzpnIhmcpm` | $0.15853728 |
| `IPR-03-R4.2-gpu-benchmark` | `ap-j3ngdiNX1tuhxjvfs7VYLI` | $0.02933507 |

These amounts match the ledger entries. Verification is in `billing_lookup_verification.json`. If rows are absent, the live lookup repeats the read-only query up to six times, 10 seconds apart, and then fails without substituting an estimate.

### Modal shutdown and resource parameters

Both benchmark launchers close the detached Modal app context in a `finally` block after the lifecycle has stopped and verified the app. The launch logs from IPR-03-R4.2-B recorded asynchronous-generator shutdown errors while the context remained open until interpreter exit.

Benchmark function registration uses `single_use_containers=True` and omits the deprecated `max_inputs` parameter. The shared resource mapping used by earlier tasks is unchanged. Worker timeout remains 1,800 seconds, with one container and zero retries.

## Preserved evidence

The original benchmark evidence and failure records under `execution_records/ipr_03_r4_2/` and `execution_records/ipr_03_r4_2_b/` are unchanged. Their SHA-256 values at the baseline are listed in `original_benchmark_evidence_sha256.txt`.

The GPU retry writes its lifecycle records under `execution_records/ipr_03_r4_2_c/lifecycle/gpu/IPR-03-R4.2-C-gpu-benchmark-retry`, and its remote output uses a new run-specific path.

The accepted CPU benchmark is recorded in `cpu_benchmark_acceptance.json`.

## Proposed GPU-only retry

| Item | Proposal |
| --- | --- |
| Run ID | `IPR-03-R4.2-C-gpu-benchmark-retry` |
| Proposed maximum expenditure | $1.75 |
| GPU | L40S |
| CPU and memory | 4 cores, 48 GiB |
| Maximum worker runtime | 1,800 seconds |
| Containers | 1 |
| Automatic retries | 0 |
| Sequence lengths | 127, 173, 202 |
| Remote output | `ipr03_r4_2/gpu_benchmark/IPR-03-R4_2-C-gpu-benchmark-retry-35ba8b98a3a1` |

Launch command, to be used only after GPU benchmark authorization:

```
IPR03_R4_PAID_EXECUTE=1 IPR03_R4_BENCHMARK_EXECUTE=1 .venv/bin/python -c 'from modal_jobs.ipr03_r4_gpu_benchmark import launch_detached_gpu_benchmark; print(launch_detached_gpu_benchmark({"run_id": "IPR-03-R4.2-C-gpu-benchmark-retry"}))'
```

The command is refused while benchmark authorization is disabled. The proposal is recorded in `gpu_retry_proposal.json`.

## Local verification

The local test suite finished with exit code 0: 1,038 tests passed and 3 were skipped. Ruff reported no lint errors. Regression tests are in `tests/test_ipr03_r42c_recovery.py`.

The suite rewrote historical records under `execution_records/t005s2b_r2/` and `execution_records/t012/`. Those files were restored to their committed contents.

## Expenditure

Preparation used no paid execution. The project ledger is unchanged: consumed total $29.55472355, with no outstanding reservations. The IPR-03-R4.2-B measured expenditure remains $0.18787235. A snapshot is in `ledger/budget_ledger_during_preparation.json`.

## Unresolved findings

- The GPU benchmark has not produced forward-time or GPU memory measurements. The retry awaits authorization.
- The corrected detached-context shutdown has been checked with mocked contexts. Its behavior on a live Modal launch is unverified until an authorized run.
- The remote model artifact listing does not contain `PROVENANCE.json`, so the remote hub revision is bound from the pinned revision after manifest verification.
- Four production blockers in `execution_records/ipr_03_r4_2/outstanding_blockers.json` remain unresolved:
  - Complete CPU chunk aggregation before final artifact locking.
  - Authenticate GPU engineering inputs.
  - Compute natural routing shifts from actual matched pairs at the locked iteration and token position.
  - Verify coverage and integrity of available T012 routing traces.
- IPR-03 remains uncleared.
