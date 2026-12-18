# T011-R2-A-R5 — IER-01 Consolidated Remediation Matrix

**Task:** T011-R2-A-R5  
**Baseline reviewed:** `8aa5508831843563c72a1a229bd6a168ad46fd03`  
**Review archive commit:** `71f2052cbbe496c4eb6674132c74336c0811d5f4`  
**Budget:** $0 (no GPU / paid Modal / permutations / sealed-test / T012)  
**Owner $15 ceiling:** reserved, untouched

## Verification scope legend

| Label | Meaning |
| --- | --- |
| **Local** | Verified under CPU mocks / unit tests; external Modal/billing not contacted |
| **Live Modal** | Requires authorized paid execution; not exercised under this $0 gate |

---

## Blocking findings (F1–F7)

### IER-01-F1 — Session independence (Critical)

| Item | Detail |
| --- | --- |
| Resolution | `PRODUCTION_RESOURCE_SPEC.single_use_containers=True`; `function_kwargs_from_spec` emits `single_use_containers` + `max_inputs=1`; runtime `get_gpu_runtime` / `build_modal_function_kwargs` gate via `require_single_use_function_kwargs`. Bindings record `container_id`, `model_init_id`, `pid`, `hostname`, `boot_time_unix`, `cuda_device_uuid`. `assert_independent_session_bindings` refuses matching `container_id` (PID equality across distinct containers allowed). |
| Code | `spec.py`, `budget.py`/`budget_types.py`, `safeguards.py`, `execute_modal.py`, `modal_jobs/t011_r2_runtime.py`, `lifecycle.py` |
| Tests | `tests/test_t011_r2_ier01_remediation.py::test_f1_*` |
| Evidence | Local kwargs gate + independence unit tests. **Live Modal:** distinct container IDs in archived remote payloads still required at first authorized run. |

### IER-01-F2 — Bootstrap replicates (Major)

| Item | Detail |
| --- | --- |
| Resolution | Production `cmd_analyze` / `analyze_retrieved_activations` default to frozen `N_BOOTSTRAP=2000`. Non-2000 values refused without `allow_test_bootstrap`. Topic-cluster estimand remains `BOOTSTRAP_ESTIMAND="topic_clustered_median"` (no estimand/threshold change). Closeout records `n_bootstrap`. |
| Code | `command.py`, `lifecycle.py`, `metrics.py`, `spec.py` |
| Tests | `test_f2_*`; demos `D1` |
| Evidence | Local. Full B=2000 scientific CI on genuine Path-C activations is **Live Modal** / post-retrieve. |

### IER-01-F3 — Monitor success semantics (Major)

| Item | Detail |
| --- | --- |
| Resolution | `validate_session_payload` requires `status==completed`, `n_records==120`, `checkpoint_integrity.ok`, `observed_runtime.ok`. `verified_termination` requires `verified is True` and matching `app_id`. `ok` requires completed + verified. CLI stop fallback on unverified SDK stop. |
| Code | `lifecycle.py` |
| Tests | `test_f3_*`; demos `D2a`/`D2b` now `ok=false` |
| Evidence | Local (MockExternalBackend). **Live Modal:** `FunctionCall.get` + `stop_and_verify` behaviour. |

### IER-01-F4 — Closeout and expenditure (Major)

| Item | Detail |
| --- | --- |
| Resolution | CLI closeout requires `--artifact-dir` with hash-verified launch/monitor/retrieve/analyze JSON; refuses dirty tree. Ledger `already_spent_usd` fed into launch/monitor watchdogs; cumulative ceiling refusal before spawn. Billing field recorded when provided. |
| Code | `command.py`, `lifecycle.py`, `safeguards.py` (`ledger_already_spent_usd`) |
| Tests | `test_f4_*`; demo `D3` SystemExit without artifacts |
| Evidence | Local artifact gates. **Live Modal:** billing reconciliation against Modal usage API. |

### IER-01-F5 — Extractor provenance (Major)

| Item | Detail |
| --- | --- |
| Resolution | Checkpoint binding v2 requires `extractor_kind`. Mocks get `MOCK-` run IDs. Retrieve/analyze require `--execution-sha` and refuse non-`path_c_remote` unless `allow_mock_artifacts`. Genuine flags derived from binding. |
| Code | `execute_modal.py`, `safeguards.py`, `lifecycle.py`, `command.py` |
| Tests | `test_f5_*`; demo `D4` retrieve/analyze refused |
| Evidence | Local. |

### IER-01-F6 — Watchdog coverage and handoff (Major)

| Item | Detail |
| --- | --- |
| Resolution | Background poller started before `app.run(detach=True)` / `spawn` and during CLI launch/monitor. Launch state persisted atomically; `normalize_launch_state` accepts nested launch stdout. Monitor deadline measured from `launched_at_unix`. Launch stop attempts app cancel. |
| Code | `modal_jobs/t011_r2_runtime.py`, `command.py`, `lifecycle.py` |
| Tests | `test_f6_*`; demo `D5` monitor from launch state → `ok=true` |
| Evidence | Local poller trip + handoff. **Live Modal:** poller during real detach/spawn. |

### IER-01-F7 — Launch-unique artifacts / resume (Major)

| Item | Detail |
| --- | --- |
| Resolution | Default `resume=False`. Launch-unique volume paths `{prefix}/{launch_id}/{session_id}`. Refuse cross-SHA / cross-launch / cross-init resume and mixed `record_init_ids`. Existing artifacts without resume → refuse. |
| Code | `t010_reuse.py`, `execute_modal.py`, `modal_jobs/t011_r2_runtime.py`, `lifecycle.py` |
| Tests | `test_f7_*` |
| Evidence | Local. **Live Modal:** volume path uniqueness on relaunch. |

---

## Non-blocking (F8–F13)

| ID | Status | Notes |
| --- | --- | --- |
| F8 | Addressed (partial) | Observed runtime now records `gpu_name`, `torch_version`, `torch_cuda_pin`, `MODAL_IMAGE_ID`, `path_switch`. Full live observation still **Live Modal**. |
| F9 | Addressed (VAD) / recorded (directions) | Remote VAD lexicon absence fails closed. Frozen directions load failure recorded as `frozen_directions_status` (reporting diagnostic). |
| F10 | Addressed | Defective assertions removed; IER acceptance tests added; temps only. Pre-existing T005-S2-H order flakes remain baseline-known (GitHub CI green historically). |
| F11 | Addressed | Invalid `clean_checkout_ci.json` corrected; original preserved under this directory. `declare_workflow_integrated` withdrawn to `false`. |
| F12 | Addressed | Preflight uses verified SHA + real working-tree state; dirty reported; launch still refuses dirty. Auth token documented as integrity check (existing). |
| F13 | Deferred | CI remains Python 3.11 vs Modal 3.12. Justification: out of $0 remediation critical path; document gap until a dedicated CI job is authorized. |

---

## Demo inversion summary

| Demo | IER-01 (REJECT) | Post-R5 |
| --- | --- | --- |
| D1 | CLI analyze used 32 | Frozen default 2000; test override explicit |
| D2a/b | `ok:true` on failure/unverified | `ok:false` |
| D3 | Closeout `$0` / null | SystemExit without `--artifact-dir` |
| D4 | Mock classified genuine | Retrieve/analyze refused |
| D5 | Monitor missing `app_id` | Monitor from launch state succeeds |

See `demos_post_fix_output.json`.

## Historical evidence

All prior T011 / T011-R1 / T011-R2 scientific archives untouched except F11 correction of the invalid CI JSON and withdrawal note in `execution_integration/summary.json`. R4 originals preserved here as `*.r4_original*`.
