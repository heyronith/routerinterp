# IER-01-R1 — Targeted remediation review of T011-R2 (IER-01 findings)

## Section A — External reviewer (original report)

### A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IER-01-R1 |
| Phase | T011-R2-A-R5 (IER-01 remediation) |
| Reviewer identity or model identifier | Claude (Anthropic), model `claude-opus-5-5`, independent engineering reviewer |
| Review date | 2026-12-18 |
| Original audited commit | `8aa5508831843563c72a1a229bd6a168ad46fd03` |
| Remediation commit | `82c09d0b38ce404c45df6637f1e3ee1d81a57865` |
| Exact reviewed commit SHA (HEAD) | `2e335d959cd311fd23c3a49f457bddefd03e858b`; differs from `82c09d0` only in three evidence files |
| Mode / budget | Read-only; $0; no GPU, Modal contact, sealed-test access, threshold changes or T012 |

### A.2 Evidence inspected

| Item | Location / citation | Status |
| --- | --- | --- |
| Remediation diff, `8aa5508..2e335d9` (43 files) | `src/routerinterp/representations/t011_r2/*`, `execution/budget*.py`, `modal_jobs/t011_r2_runtime.py`, tests | verified (read) |
| Team resolution matrix and post-fix demos | `execution_records/t011_r2/ier_01_remediation/` | read; not relied on (independent demos below) |
| My original demonstrations, re-run unchanged | `local_verification/demos_original.py` | verified: aborts at step 1 (closeout now refuses) |
| Independent post-fix demonstrations and new probes | `local_verification/demos_r1.py`, `demos_r1_output.json` | verified ($0, CPU, mocks only) |
| Modal SDK single-use compatibility | `local_verification/modal_sdk_check.py`, `modal_sdk_check_output.json`; `modal==1.7.0` (pinned in `pyproject.toml`) | verified locally; no Modal contact |
| Projection bootstrap estimand | `local_verification/projection_estimand.py`, `projection_estimand_output.json` | verified |
| GitHub Actions run 50361099624 | head `82c09d0`, success: 812 passed, 8 skipped, ruff clean, Python 3.11 | verified via `gh` |
| Local full suite at HEAD | 820 tests: 28 failures (all network-blocked in my sandbox), 12 skipped; tracked `execution_records/t005s2b_r2/*.json` were modified by the run | verified |
| Live Modal behaviour | — | inaccessible ($0) |

### A.3 Executive assessment

**Extraction path: remediated.** The F1–F3 and F5–F7 defects in the launch → monitor → retrieve path are fixed and fail closed:
- **F1.** Single-use containers are configured, and session-independence bindings (distinct `container_id`) are enforced at retrieve and analyze.
- **F2.** Bootstrap is 2,000 everywhere; other values are refused.
- **F3.** Monitor requires completed, valid session payloads and verified termination.
- **F5.** Extractor provenance is bound into checkpoints and mocks are refused.
- **F6.** A background poller runs, launch state is persisted, and the monitor deadline is measured from launch.
- **F7.** Directories are unique per launch, and resume across model initializations is refused.

**Modal compatibility.** Modal 1.7.0 accepts `single_use_containers=True`. It also still accepts the redundant `max_inputs=1`, with a deprecation warning, and maps it to single-use.

**Two problems remain, both after extraction:**
1. **F4, closeout, is only partially resolved.**
   - Billing reconciliation is optional metadata. A closeout of a paid run with no billing records `expenditure_usd: 0.0`.
   - The CLI "hash verification" compares each artifact with itself.
   - No cross-artifact consistency is checked.
   - T011-R2 spend never enters the ledger that feeds the cumulative ceiling.
2. **New defect R1-N1 (Major).** The projection gate does not estimate the frozen statistic.
   - `compare_projection_pairs` (`analysis.py:303-361`) bootstraps a median of *within-topic* Spearman values computed on 4–8 records per topic, rather than the paired-projection Spearman across the masked records.
   - Its fallback copies the global value once per topic, which gives a zero-width CI.
   - In simulation, the gated statistic failed when the frozen statistic was 0.922. It produced degenerate `[1.0, 1.0]` CIs for the relaxation-versus-calmness contrast, and a zero-width pass through the fallback.
   - IER-01 missed this: I had checked the contrast masks but not this estimator.

The extraction run cannot change either issue: both are analysis or closeout code. A controlled extraction is therefore acceptable now, provided `analyze` and `closeout` stay blocked until both are fixed and reviewed. Fixing the estimator before anyone sees results keeps the pre-specification intact.

### A.4 Findings — disposition of IER-01 findings

| ID | Original severity | Disposition | Evidence (independent) |
| --- | --- | --- | --- |
| F1 Session independence | Critical | **RESOLVED** (fail-closed; live confirmation is an acceptance criterion) | `function_kwargs` = `single_use_containers: true, max_inputs: 1, max_containers: 1, retries: 0`. Modal 1.7.0 accepts it and documents that "containers will shut down after handling a single input". `assert_independent_session_bindings` refuses missing or equal `container_id` (`safeguards.py:239-275`). |
| F2 Bootstrap | Major | **RESOLVED** | CLI `analyze` default gives `n_bootstrap` values `[2000]` only; `n_bootstrap=32` is refused ("production analysis requires n_bootstrap=2000"). |
| F3 Monitor semantics | Major | **RESOLVED** (live `FunctionCall.get` timing is an acceptance criterion) | D2a (failed sessions, unverified stop) and D2b (`stopped` without `verified`) both give `ok: false, verified_termination: false`. `validate_session_payload` is at `lifecycle.py:227-247`. |
| F4 Closeout and expenditure | Major | **PARTIALLY RESOLVED**, blocks closeout | `closeout` without `--artifact-dir` refuses, and a dirty tree is refused. **But:** (a) CLI `closeout` given mutually inconsistent artifacts (monitor failed, unverified termination, synthetic analyze with `n_bootstrap: 32`, launch and monitor app IDs differing) and no billing records `gpu_jobs_executed: true, expenditure_usd: 0.0, billing: null` (D3b). (b) `command.py:624-628` loads payloads from the files and `lifecycle.py:733-737` then compares them with the same files, which is a tautology; `test_f4_closeout_refuses_altered_artifact` exercises only the in-memory path. (c) Billing is optional (`lifecycle.py:738-740`), and CLI closeout passes none. (d) `ledger_already_spent_usd` reads `results/budget_ledger.json`, but no T011-R2 code records consumption, so a relaunch is not cumulatively capped unless the ledger is updated by hand. |
| F5 Provenance | Major | **RESOLVED** | Retrieve and analyze without `--execution-sha` are refused. A mock tree is refused (`MOCK-` run IDs, `extractor_kind`). With the explicit mock flag, the output is labelled `synthetic: true, genuine_retrieved_activations: false`. |
| F6 Watchdog and handoff | Major | **RESOLVED** (poller behaviour during a real `app.run` is a live criterion) | Nested launch stdout is consumed by `monitor --state-path` (`ok: true` with verified stop). A launch timestamped 5,000 s earlier trips the aggregate deadline at `monitor_start`. The poller starts before `app.run` and `spawn` (`t011_r2_runtime.py`). |
| F7 Resume | Major | **RESOLVED** | Re-extraction into an existing session directory is refused ("model_init_id mismatch; refuse cross-initialization resume"). Remote `resume=False`, and Volume paths are unique per launch. |
| F8 Observed runtime | Minor | **PARTIALLY RESOLVED** | `gpu_name`, `torch_version`, `MODAL_IMAGE_ID` and `path_switch` are now *recorded* (`t011_r2_runtime.py:145-170`) but not *verified*: `verify_observed_runtime_properties` fields are unchanged, and `dtype` is still `str(torch.bfloat16)`, not the parameter dtype. Covered by a live criterion. |
| F9 Silent fallbacks | Minor | **RESOLVED** | A missing lexicon now raises; a failure to load frozen directions is recorded. |
| F10 Tests | Minor | **PARTIALLY RESOLVED** | 20 new remediation tests; mock artifacts are now asserted non-genuine. The altered-artifact test misses the CLI path. The full suite still modifies tracked `execution_records/t005s2b_r2/*.json`. |
| F11 Evidence integrity | Minor | **RESOLVED** | The CI record is corrected and the original is preserved as `clean_checkout_ci.r4_original_invalid.json`. The integration declaration is withdrawn. |
| F12 Preflight and auth wording | Advisory | **RESOLVED** (preflight now uses the verified SHA); auth-token wording unchanged (advisory) | |
| F13 CI Python 3.11 vs 3.12 | Advisory | **UNRESOLVED** (advisory; non-blocking) | Run 50361099624 still uses Python 3.11. |

### A.4b New findings

#### IER-01-R1-N1 — Projection gate does not estimate the frozen statistic (Major; blocks `analyze`, not extraction)

- **Evidence.**
  - `analysis.py:303-361` (`compare_projection_pairs`). For each iteration it computes the global Spearman (reported in `per_iteration`, never gated). It then computes a Spearman *within each topic* on the masked records (`analysis.py:323-330`): 8 records per topic for the two "versus other affect" contrasts and 4 for relaxation versus calmness. The median of those values, pooled over topic × iteration, is what is bootstrapped and gated against 0.90.
  - When no within-topic value exists, the fallback (`analysis.py:331-338`) appends the *global* value once per topic. That fabricates 15 identical clusters per iteration, and the topic bootstrap then reports a zero-width CI with `n_topics: 15`.
  - The frozen metric definition is "Spearman and Pearson of paired projections" (`execution_records/t011_r2/metrics_and_acceptance_criteria.json`). No frozen document specifies within-topic aggregation.
  - Simulation through the actual function (15 topics, 8 iterations, 2,000 replicates; `projection_estimand_output.json`):

    | Records per topic | Frozen (global) median | Gated median | Gated CI | Decision |
    | --- | --- | --- | --- | --- |
    | 8 | 0.922 | 0.857 | [0.821, 0.881] | fail |
    | 4 | 0.978 | 1.000 | [1.000, 1.000] | pass (zero width) |
    | 4 | 0.928 | 0.900 | [0.80, 1.00] | inconclusive |
    | 2 (fallback) | 0.903 | 0.903 | [0.903, 0.903] | pass (zero width) |

- **Consequence.** The projection component of the unified decision can pass or fail independently of the frozen statistic. Its CI is invalid: degenerate for 4-record topics and fabricated in the fallback.
- **Remediation (before `analyze` is ever run on genuine activations).**
  - Gate on the frozen statistic: Spearman of paired projections across all masked records, per iteration, summarised by the median over iterations and then per contrast.
  - Compute the topic-clustered CI by resampling topics and *recomputing* that statistic on the resampled records, keeping paired records together.
  - Delete the fallback, or make it return `inconclusive`.
  - Record the estimator definition in the protocol as a written, attributed clarification approved by the research lead. The 0.90 threshold is unchanged.
- **Acceptance.**
  - Unit tests show the gated observed statistic equals the median over iterations of the global per-iteration Spearman.
  - Its CI has non-zero width whenever the records are not identical.
  - No path produces a CI from replicated values.
  - Re-running `projection_estimand.py` gives gated observed equal to the frozen value in every scenario.

#### IER-01-R1-N2 — Deprecated `max_inputs` alongside `single_use_containers` (Advisory)

`execution/budget.py:157-160` emits both. Modal 1.7.0 warns that "`max_inputs` … is deprecated", maps `max_inputs == 1` to single-use, and accepts both together. Behaviour is correct at the pinned version. Before any SDK upgrade, drop `max_inputs` and relax `require_single_use_function_kwargs` (`safeguards.py:286-297`) accordingly.

### A.5 Alternative explanations

- Within-topic Spearman may have been intended to remove topic-level variance. If so, that is a methodological change that needs written approval, and it still requires a valid CI and no fabricated fallback.
- `container_id` uses `MODAL_TASK_ID`, falling back to `HOSTNAME`. If Modal populates neither distinctly, analysis refuses. That fails closed but would waste the run, hence the live criterion below.

### A.6 Unverified or inaccessible evidence

Not observable at $0; each is covered by a live criterion:
- Modal server-side honouring of single-use
- population of `MODAL_TASK_ID`
- `FunctionCall.get` timeout semantics
- poller behaviour during a real `app.run(detach=True)`
- `modal volume get` layout
- L40S, torch and checkpoint observation
- real cost and billing lag

### A.7 Final verdict

**APPROVE WITH CONDITIONS — controlled paid extraction only** (preflight → launch → monitor → retrieve), under the owner's authorization and the existing $15 ceiling. `analyze` and `closeout` remain **blocked** until R1-N1 and the F4 residuals are fixed and pass a targeted review. T012 stays blocked.

**Pre-launch conditions** (no code change to the extraction path required):
1. Commit the authorization change at a clean SHA. Run `preflight` with `already_spent_usd` taken from a ledger that includes all T011-R2 spend to date: envelope ≤ $3.4456 and cumulative ≤ $15.00.
2. Launch with `--state-path`, and archive the launch state file unmodified.
3. Do not run `analyze` on any retrieved tree, and do not inspect projection or direction results, until R1-N1 is fixed and reviewed.

**Live acceptance criteria** (all must hold; record each in the run's evidence):
1. Modal registers the function with `single_use_containers=True`. A `max_inputs` deprecation warning is acceptable.
2. Both session payloads are `status: completed`, `n_records: 120`, `checkpoint_integrity.ok: true` and `observed_runtime.ok: true`.
3. Each `remote_payload.json` shows `gpu_name` containing "L40S", `torch_version` starting "2.6.0", a CUDA version of 12.4, the checkpoint ID `checkpoint_0119210` with manifest SHA `9737e916…`, `path_switch.ok: true` and `policy_id` `ITR-01-R3-path-C-locked`. These are checked manually because F8 is only recorded.
4. Bindings show `extractor_kind: path_c_remote`; `container_id` non-null in both sessions and different between A and B; one `model_init_id` per session; `launch_id` equal to the app ID; `execution_sha` equal to the launch SHA.
5. Monitor returns `ok: true` and `verified_termination: true`, with evidence `state` STOPPED or DISABLED and `app_id` matching.
6. Retrieve verifies integrity for both sessions, with 120 activation files each.
7. Wall time from launch is ≤ 2,110 s. Measured Modal cost, taken from billing once available, is ≤ $3.4456 and recorded in the ledger before any further launch.

**Abort conditions** (stop, verify termination, record and do not relaunch without new authorization):
- Any session payload fails validation.
- `container_id` is missing or equal across sessions.
- Any observed runtime mismatch: not L40S, torch not 2.6.0, checkpoint or tokenizer hash mismatch, or Path-C not enforced.
- The aggregate deadline is reached.
- Termination is unverified. Immediately run `modal app stop -y <app_id>`, confirm STOPPED with `modal app list`/`info`, and treat the run as invalid until termination is confirmed.
- Cumulative spend including this launch would exceed $15.00, or billed cost exceeds the envelope.
- Any attempt at automatic retry or resume.

**Conditions to unblock `analyze` and `closeout`** (targeted review):
- **R1-N1** fixed per its acceptance criteria.
- **F4 residuals:**
  - Closeout must refuse when `gpu_jobs_executed` is true without a billing record (source plus measured USD).
  - It must refuse inconsistent artifacts: launch, monitor and state app IDs; `launch_id`; `execution_sha` across launch, retrieve and analyze; the analyze activations root matching the retrieve destination; and `n_bootstrap == 2000`.
  - It must verify artifacts against hashes written when each stage ran, not re-read copies.
  - It must append the measured cost to the ledger.
  - Add a CLI-path test for each refusal.
