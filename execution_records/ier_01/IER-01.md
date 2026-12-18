# IER-01 — Independent Engineering Review of the T011-R2 paired extraction-session reproducibility implementation

## Section A — External reviewer (original report)

### A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IER-01 |
| Phase | T011-R2 (through T011-R2-A-R4 execution integration) |
| Reviewer identity or model identifier | Claude (Anthropic), model `claude-opus-5-5`, acting as independent senior ML research engineer |
| Review date | 2026-12-18 |
| Exact reviewed commit SHA | `8aa5508831843563c72a1a229bd6a168ad46fd03` |
| Mode / budget | Read-only review of implementation; $0; no GPU, no Modal jobs, no sealed-test access |

### A.2 Evidence inspected

| Item | Location / citation | Status |
| --- | --- | --- |
| CLI command surface | `src/routerinterp/representations/t011_r2/command.py` | verified (read in full) |
| Launch, monitor, retrieve, analyze, closeout | `t011_r2/lifecycle.py`, `t011_r2/execute_modal.py`, `modal_jobs/t011_r2_runtime.py` | verified |
| Frozen spec, pins, budget, authorization | `t011_r2/spec.py`, `pins.py`, `budget.py`, `authorization.py`, `safeguards.py` | verified |
| Statistics and contrasts | `t011_r2/analysis.py`, `metrics.py`, `contrasts.py`; `t011/spec.py` (`N_BOOTSTRAP = 2000`) | verified |
| Sample and historical loaders | `t011_r2/pilot_catalog.py`, `historical_loader.py`, `activations.py`; `execution_records/t011_r2/sample_pilot.json` | verified, recomputed locally |
| Watchdog and termination primitives | `src/routerinterp/execution/watchdog.py`, `execution/modal_cancel.py`, `execution/budget.py` | verified |
| Readiness declarations | `execution_records/t011_r2/**` (69 files, 6 hash manifests) | verified: all 117 hashes match; 1 file is invalid JSON |
| T011-R2 tests | `tests/test_t011_r2_*.py` | verified: 53 of 53 pass locally (CPU) |
| GitHub Actions | run 50346442406 on `8aa5508` (792 passed, 8 skipped, ruff clean, torch 2.6.0 CPU, Python 3.11); run 50228082554 on `45bcbc6` failed (missing development catalog) | verified via `gh` |
| Local demonstrations | `execution_records/ier_01/local_verification/` | verified (this review, $0) |
| Live Modal behaviour (poll, volume get, container reuse, billing) | — | inaccessible (no paid execution permitted) |

### A.3 Executive assessment

The scientific core is largely sound:

- The frozen 120-record discovery sample reproduces exactly: 15 topics × 4 categories × 2 records each, all in the discovery partition, with text hashes bound.
- Activation extraction stacks eight distinct recurrence iterations of end-of-core last-token states and refuses duplicated or fabricated ones.
- Contrast masks are correct.
- The underlying `stop_and_verify_app` primitive is strict: it requires a STOPPED or DISABLED state and a matching app ID.

The production path that would carry a paid run is **not** ready, and several readiness declarations are inaccurate:

- **Concern 1 (confirmed).** CLI `analyze` runs activation and projection bootstraps with 32 replicates, while the session probe uses 2,000. The frozen project value is 2,000. At 32 replicates the CI bounds are about 18× noisier and about 7% narrower.
- **Concern 2 (confirmed).** `monitor` reports `ok: true, status: completed` when both sessions return `failed` and when termination is unverified. It also accepts `stopped` without `verified`.
- **Concern 3 (confirmed).** CLI `closeout` consumes nothing. It records `gpu_jobs_executed: false`, null decisions and $0 spend. No billing reconciliation exists anywhere in the production path.
- **Concern 4 (confirmed).** Mock-extracted activations written to disk pass `retrieve --local-only` and `analyze` as `genuine: true, synthetic: false`. The checkpoint binding carries no extractor provenance, and the tests assert this behaviour.
- **Concern 5 (confirmed).** No background watchdog poller is started anywhere in T011-R2, so blocking calls such as `app.run(detach=True)` and `spawn` are unguarded. The launch watchdog's stop function in the CLI only flips a local token. The CLI launch output cannot be fed to `monitor --state-path`, so the paid run's termination verification would not run through the CLI.
- **Additional (Critical).** Session independence, the experiment's core manipulation, is not guaranteed. Both sessions are spawned onto one function with `max_containers=1` and no single-use setting. Modal reuses a container after it finishes an input, so session B can run in the same container and process as session A. The process-isolation and cold-initialization assertions are self-supplied strings that nothing checks.

Worst-case spend remains bounded by Modal function timeouts: 2 × (1,800 + 300) s on L40S, consistent with the recorded $3.45 envelope under the $15 ceiling. The financial risk is therefore small. The scientific and evidential risks are not.

### A.4 Findings

Severity follows `AGENTS.md`: Critical, Major, Minor, Advisory.

| ID | Severity | Title | Blocks paid launch? |
| --- | --- | --- | --- |
| IER-01-F1 | Critical | Session independence not enforced (container reuse; self-asserted isolation) | Yes |
| IER-01-F2 | Major | Production analysis uses 32 bootstrap replicates instead of the frozen 2,000 | Yes |
| IER-01-F3 | Major | Monitor reports success for failed sessions and unverified termination | Yes |
| IER-01-F4 | Major | CLI closeout ignores prior artifacts; no billing reconciliation or cumulative spend | Yes |
| IER-01-F5 | Major | Mock activations on disk classified as genuine; no extractor provenance | Yes |
| IER-01-F6 | Major | Watchdog coverage gaps and a broken launch→monitor handoff | Yes |
| IER-01-F7 | Major | Volume resume can reuse earlier activations or mix two model loads within a "session" | Yes |
| IER-01-F8 | Minor | Observed runtime identity mostly compares pins to pins | No (fix before launch recommended) |
| IER-01-F9 | Minor | Silent fallbacks: frozen directions and VAD lexicon | No |
| IER-01-F10 | Minor | Tests encode defects as expected behaviour; order-dependent tests mutate tracked records | No (but F2–F7 fixes need tests) |
| IER-01-F11 | Minor | Evidence integrity: invalid-JSON CI record; readiness overstated | No |
| IER-01-F12 | Advisory | CLI preflight hardcodes SHA and clean tree; auth token is an integrity check, not authorization | No |
| IER-01-F13 | Advisory | CI Python 3.11 differs from the Modal image's Python 3.12 | No |

#### IER-01-F1 — Session independence not enforced (Critical)

- **Evidence.**
  - `spec.py:75` sets `"max_containers": 1` and `spec.py:72` sets `scaledown_window_seconds: 10`. `execution/budget.py:143-157` maps no single-use or `max_inputs` option.
  - `modal_jobs/t011_r2_runtime.py:441` spawns both sessions back to back on one registered function.
  - Modal's documentation says a container is available for reuse after it finishes an input (https://modal.com/docs/guide/functions). With one container allowed, session B's queued input is normally served by session A's warm container: same OS process, same CUDA context and allocator state.
  - `t011_r2_runtime.py:263-264` passes `"process_isolation": "separate_os_process_required"` and `"model_initialization": "cold_load_from_pinned_checkpoint"` as constants. `execute_modal.py:262-265` then "verifies" those same constants.
  - Neither the pid nor a container ID is compared between sessions, and the analysis reads nothing from `remote_payload.json`.
  - The launch note at `t011_r2_runtime.py:472` ("independent OS processes with cold model loads") is not guaranteed by the configuration.
- **Consequence.** T011-R2 measures reproducibility across *independent session lifecycles*. If B runs in A's process, a passing result overstates independence and a failure cannot be attributed. Nothing in the evidence would reveal it.
- **Remediation.**
  - Declare the function single-use, using Modal's single-use-container option (formerly `max_inputs=1`), and allow two containers or accept sequential cold starts.
  - Record container ID, hostname, pid, boot time and CUDA device UUID per session in the checkpoint binding.
  - Make retrieve and analyze refuse when the session identifiers coincide.
- **Acceptance.**
  - A unit test asserts the single-use kwarg is present in `function_kwargs`.
  - The analysis refuses any pair whose container ID or pid matches.
  - The live run's archived evidence shows distinct container IDs.

#### IER-01-F2 — Bootstrap replicates (Major)

- **Evidence.**
  - `command.py:210` (`cmd_analyze(..., n_bootstrap: int = 32)`) and `lifecycle.py:364` (`analyze_retrieved_activations(..., n_bootstrap: int = 32)`).
  - The argparse surface (`command.py:365-375`) exposes no `--n-bootstrap`, so CLI `analyze` always uses 32.
  - The frozen project constant is `t011/spec.py:14` `N_BOOTSTRAP = 2000`. `analysis.py` and `metrics.py` default to 2,000.
  - The session probe (`metrics.py:220`, t011_r1 `clustered_bootstrap_auroc`) still uses 2,000, so a single run mixes 32 and 2,000. The local demo shows `[32, 2000]`.
  - Monte Carlo over 200 seeds (15 topics × 8 records, median near 0.95): at B = 32, the SD of `ci95_low` across seeds is 0.0018 against 0.0001 at B = 2,000, and the mean CI width is 0.0169 against 0.0182.
- **Consequence.** Pass, fail and inconclusive calls depend on CI bounds and on the 0.20 width gate. With 32 replicates they are noisier and anti-conservative, which is a silent protocol deviation.
- **Remediation.** Default every production entrypoint to `N_BOOTSTRAP` imported from the frozen spec. Refuse any other value in production, allowing smaller values only through an explicit test-only flag. Record the realized replicate count in the closeout.
- **Acceptance.** CLI `analyze` output reports `n_bootstrap == 2000` for every component, and a test fails if any production default differs.

#### IER-01-F3 — Monitor success semantics (Major)

- **Evidence.**
  - `lifecycle.py:206-218` stores each poll payload with no check of its `status`, `n_records`, `checkpoint_integrity` or `observed_runtime`.
  - `lifecycle.py:219-225` marks `status = "completed"` regardless.
  - `lifecycle.py:249-261` returns `ok: True` even when `stop_evidence` is unverified, and computes `verified_termination` as `ok or stopped` (`lifecycle.py:258-259`).
  - The CLI fallback (`modal_cancel.cli_stop_and_verify`) is never attempted when `App.lookup` or verification fails.
  - Local demo: both sessions `failed` plus `{"ok": false, "verified": false}` stop evidence gives `ok: true, status: completed, verified_termination: false`. `{"stopped": true, "verified": false}` gives `verified_termination: true`.
  - The underlying `execution/modal_cancel.stop_and_verify_app` is strict, so the defect is in the T011-R2 wrapper.
- **Consequence.** A failed paid run can be recorded as a completed one, and an app left running can be recorded as terminated.
- **Remediation.**
  - Require each payload to have `status == "completed"`, `n_records == 120`, `checkpoint_integrity.ok` and `observed_runtime.ok`.
  - Set `verified_termination = stop_evidence.get("verified") is True and app_id_matched`.
  - Make `ok` depend on both conditions.
  - On verification failure, invoke the CLI stop fallback and re-verify.
- **Acceptance.** Tests cover a failed session, a partial session, an unverified stop and a `stopped`-only stop. Each must produce `ok: false`.

#### IER-01-F4 — Closeout and expenditure (Major)

- **Evidence.**
  - `command.py:403` calls `cmd_closeout()` with no arguments. Its defaults (`command.py:228-245`) are `launch=monitor=retrieve=analyze=None` and `expenditure_usd=0.0`.
  - It uses `require_verified_git_sha(allow_dirty=True)`.
  - `record_execution_status` (`lifecycle.py:424-458`) only returns a dict. It persists nothing, records no `verified_termination` and no `n_bootstrap`, and performs no billing query.
  - Local demo: CLI closeout reports `gpu_jobs_executed: false, monitor_ok: false, analyze_ok: false, unified_decision: null, expenditure_usd: 0.0`.
  - Historical spend never reaches the expenditure watchdogs. `cmd_launch` defaults `already_spent_usd=0.0` (`command.py:66`), and `launch_modal_extraction` does not forward it to `runtime.launch_paired_sessions` (`execute_modal.py:731-736`). The "$15 cumulative" ceiling is therefore per-launch in practice.
  - The watchdogs record the projected envelope, not observed spend (`lifecycle.py:221`).
- **Consequence.** The paid run's record would not satisfy the `AGENTS.md` provenance rule (measured costs, artifacts and logs), and repeated launches are not cumulatively capped.
- **Remediation.**
  - Persist launch, monitor, retrieve and analyze outputs to `execution_records/t011_r2/<run>/`.
  - Have `closeout` require and hash-verify them and refuse a dirty tree.
  - Reconcile against Modal billing or usage (reuse the T011-R1 phase-aware reconciliation) and against the ledger.
  - Feed ledger-derived `already_spent_usd` into every watchdog.
- **Acceptance.**
  - `closeout` with a missing or altered artifact fails.
  - The record contains `verified_termination`, `n_bootstrap`, the measured cost and the billing source.
  - A second launch is refused once cumulative spend exceeds the ceiling.

#### IER-01-F5 — Genuine versus synthetic provenance (Major)

- **Evidence.**
  - `run_session_extraction` accepts mock extractors (`execute_modal.py:255-258`) and writes the same checkpoint schema and the same production run IDs. The binding at `execute_modal.py:309-319` and the per-record artifact at `execute_modal.py:345-355` carry no extractor identity, `is_mock`, observed runtime or container evidence.
  - `retrieve` and `analyze` hard-code `genuine_artifacts: True` and `genuine_retrieved_activations: True` (`command.py:193`, `lifecycle.py:318`, `lifecycle.py:415`).
  - The only discriminator is `execution_sha`, and CLI `--execution-sha` is optional, so the SHA check is skipped by default (`safeguards.py:290-297`).
  - Local demo: 120 mock records per session from `picklable_mock_extract_factory` produce `retrieve --local-only` → `genuine_artifacts: true` and `analyze` → `synthetic: false, genuine_retrieved_activations: true`.
  - `tests/test_t011_r2_execution_integration.py:146,175` assert this as expected behaviour.
- **Consequence.** Synthetic results could be archived as scientific results, contrary to the `AGENTS.md` rule against fabricating results.
- **Remediation.**
  - Bind `extractor_kind` (`path_c_remote` or `mock`), observed runtime, container identity and the remote `function_call_id` into the checkpoint binding hash.
  - Make `--execution-sha` mandatory for retrieve and analyze.
  - Refuse `extractor_kind != path_c_remote` in production, and derive the genuine flags from the binding.
  - Give mocks distinct run IDs.
- **Acceptance.** The same demo, run against a mock-generated tree, fails with a provenance error, and the tests assert refusal.

#### IER-01-F6 — Watchdog coverage and launch→monitor handoff (Major)

- **Evidence.**
  - `AggregateWatchdog` enforces only at `check()`/`mark_stage()` unless `start_background_poller()` is running. Its own docstring requires the poller before blocking Modal calls (`execution/watchdog.py:95-101`).
  - No T011-R2 code starts it. `t011_r2_runtime.py:410-412` starts the watchdog and then blocks in `app.run(detach=True)`; `spawn` at `:441` is likewise unguarded.
  - `cmd_launch` creates a second watchdog whose stop function only cancels a local token (`command.py:79-87`).
  - The launch result is printed, not persisted. Its shape (`{"launch": {"app_id", ...}}`) does not match what `cmd_monitor` reads (`state["app_id"]`, `command.py:126-127`). Local demo: `monitor` given the launch stdout as `--state-path` fails with "monitor requires app_id".
  - CLI `monitor --app-id` alone fails for lack of `sessions_spawned`.
  - The monitor watchdog restarts with a fresh 2,110 s budget (`lifecycle.py:197`), so launch time and the gap before monitoring are uncovered.
- **Consequence.** Through the CLI, a paid launch cannot be monitored or termination-verified without hand-editing state. Cost stays bounded only by Modal function timeouts (about $3.45).
- **Remediation.**
  - Persist launch state atomically (app ID, call IDs, launch time, envelope, already-spent).
  - Have `monitor` consume that file and set its aggregate deadline from the launch time.
  - Start the background poller before `app.run` and `spawn`.
  - Make the launch-phase stop function stop the app.
- **Acceptance.** An end-to-end CLI test (mock backend) of launch → monitor via `--state-path`, with an injected delay, trips the aggregate deadline measured from launch and records a verified stop.

#### IER-01-F7 — Resume semantics and session independence (Major)

- **Evidence.**
  - The remote session runs with `resume=True` (`t011_r2_runtime.py:274`) into a fixed Volume path per session.
  - `run_session_extraction` resumes from `completed_ids` whenever the execution SHA and run ID match (`execute_modal.py:287-304`).
  - A relaunch at the same SHA therefore returns "completed" using earlier activations, or silently mixes records from two model loads.
  - Only the latest pid is kept (checkpoint `extra`). No per-record init ID exists.
  - Directories left by a different SHA make every relaunch fail until manually cleared; no cleanup procedure exists.
- **Consequence.** It defeats the independent-lifecycle design in the same way as F1.
- **Remediation.**
  - Use a launch-unique output directory, for example including the app ID.
  - Refuse resume across model initializations for this experiment, or record the init ID per record and refuse mixed sessions in analysis.
  - Document a pre-launch Volume-clean check.
- **Acceptance.** A test where a second launch finds existing artifacts refuses or starts fresh, and the analysis refuses sessions with more than one init ID.

#### IER-01-F8 — Observed runtime identity (Minor)

`_observed_runtime_from_load` (`t011_r2_runtime.py:136-161`) hard-codes `gpu`, `dtype`, `pinned_image_id`, `policy_id`, `path_id`, `batch_size` and `special_token_policy` from pins. Only the checkpoint hash and ID, the hub revision and the tokenizer hash are actually observed. `verify_runtime_identity(expected_runtime_identity())` compares pins with themselves.

**Remediation:** record `torch.cuda.get_device_name()`, `torch.__version__`, `torch.version.cuda`, the Modal image ID (`MODAL_IMAGE_ID`), the parameter dtype and the `apply_locked_path_c` result, and verify those values.

#### IER-01-F9 — Silent fallbacks (Minor)

- `lifecycle.py:393-396` swallows the failure to load the frozen T011-R1 directions. This affects reporting diagnostics only, but the omission is unrecorded.
- `t011_r2_runtime.py:221-226`: the comment says "fail closed" while the code passes when the VAD lexicon is absent.

**Remediation:** record both conditions explicitly in the result and refuse if the protocol requires them.

#### IER-01-F10 — Test adequacy (Minor)

- The 53 T011-R2 tests and the 792-test CI pass, but none would catch F1–F7. Several assert the defective behaviour (`test_t011_r2_execution_integration.py:92,146,171,175`).
- Running the wider suite locally modified tracked records (`execution_records/t005s2b_r2/*.json`).
- `clean_checkout_ci.json` itself reports order-dependent failures in `test_t005s2h*`.

**Remediation:** add negative tests for F2–F7, make tests write only to temporary directories, and fix the order dependence.

#### IER-01-F11 — Evidence integrity (Minor)

- `execution_records/t011_r2/execution_integration/clean_checkout_ci.json` is not valid JSON (Python string concatenation in `pytest_note`), although it is hash-bound.
- `summary.json` declares `declare_workflow_integrated: true` with a single blocker (AUTH). F1–F7 contradict that.

**Remediation:** fix the record in a new commit (preserving the original) and withdraw the integration declaration until re-review.

#### IER-01-F12 — Advisory

- CLI preflight passes `git_commit_sha="preflight-local", working_tree="clean"` (`command.py:58-62`), so its preflight result is not evidence of a clean execution SHA. (`launch_modal_extraction` does verify the SHA.)
- `mint_auth_token` is a deterministic hash of public values. It is a payload-consistency check; the real gate is the committed `GPU_EXECUTION_AUTHORIZED` flag. Describe it accordingly.

#### IER-01-F13 — Advisory

CI runs Python 3.11, while the Modal image uses Python 3.12 (commit `3dcac39`). Add a 3.12 job or document the gap.

### A.5 Alternative explanations

- Modal could, in practice, start a fresh container for session B (for example if A's container is evicted). F1 is a guarantee failure, not a certain failure, but the experiment needs the guarantee.
- 32 replicates may have been intended only for fast integration tests. The production entrypoints, however, take that default with no way to override it from the CLI.
- The mock-as-genuine path needs an operator to point `analyze` at a mock tree. The absence of any provenance discriminator makes that mistake undetectable after the fact.

### A.6 Unverified or inaccessible evidence

Not observable at $0 and to be verified during the first authorized run:

- live `FunctionCall.get(timeout=...)` behaviour
- `modal volume get` directory layout
- actual container placement of the two sessions
- remote image import layout
- Path-C load on L40S, and real wall time and cost
- billing lag

I also did not inspect the development catalog: it is absent locally, so the cross-check is skipped, and fixture-to-manifest text hashes were verified instead. Sealed test data was not accessed.

### A.7 Final verdict

**REJECT.**

One Critical (F1) and six Major findings (F2–F7) sit in the production execution path that a paid run would use. Re-review should be limited to the remediation of F1–F7, with the acceptance tests listed above, plus corrected readiness evidence. Paid launch and T012 must not proceed until it clears.
