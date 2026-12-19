# IER-01-R2 — Final Blinded Statistical and Closeout Review of T011-R2

| Item | Value |
|---|---|
| Repository | `heyronith/routerinterp` |
| Reviewed HEAD | `405f6dc8aeb157c73d5fdeac1d33fd834a73cb5c` |
| Preserved GPU execution | `e0dce79d2adc358718cf2c64917d5ea9e448811c` (extraction archived at `530dab1`) |
| Evidence reviewed | `execution_records/t011_r2/closeout_correction/`, `execution_records/t011_r2/paired_extraction/` |
| Prior review | IER-01-R1 at `2e335d9` (`execution_records/ier_01_r1/`) |
| Mode | Read-only, blinded. $0. No GPU or Modal. No genuine activations loaded. No analysis output exists or was read. Cross-session activation hashes were deliberately **not** compared, because that would reveal the reproducibility outcome. |
| CI at HEAD | Run 50398004105: success (833 passed, 8 skipped). Local: 41/41 T011-R2-C/expenditure/remediation tests pass; ruff clean. |

## Decisions

| Gate | Decision |
|---|---|
| **Scientific analysis** (`command analyze` on the archived T011-R2-B activations) | **APPROVE WITH CONDITIONS** |
| **Scientific closeout** (`command closeout`, ledger finalization, T011-R2 completion) | **REJECT** |

**Material statistical blockers: none.** R1-N1 is closed and the frozen protocol is unchanged.
The closeout rejection rests on **administrative and engineering deficiencies**: R2-F1, R2-F2 and R2-F3, all Major. None of them changes any statistic.

### Conditions on analysis (all $0, CPU only)
1. Run from a clean tree at a single recorded commit. Do not use `--allow-mock-artifacts` or `--allow-test-bootstrap`. Use `--execution-sha e0dce79…`.
2. In the same session, first rerun `integrity.verify_activation_integrity_against_manifest` against the committed `paired_extraction/retrieve.json` (sealed at `530dab1`). Archive its result next to the analysis output (R2-F5).
3. Commit the analysis output unmodified with its SHA-256 and the analysis commit SHA. Then stop for review. Do not interpret results before closeout is cleared.
4. Report, for every projection gate, how many iterations had a defined correlation and how many bootstrap replicates were valid. Any value below 8 or below 2,000 is treated as inconclusive pending review (R2-F4).

## Objective 1 — R1-N1 closure: **RESOLVED (verified)**

`compare_projection_pairs` (`analysis.py:305`) now calls these two functions in `metrics.py`:
- `median_per_iteration_global_spearman` computes the tie-aware Spearman over all matched records within each iteration, then takes the median over the 8 iterations.
- `topic_clustered_bootstrap_projection_spearman` (`metrics.py:139`) resamples whole topics with replacement, keeps paired records together, and recomputes that same statistic. It uses 2,000 replicates and a PCG64 seed.

The within-topic pooling and the per-topic fallback were both removed.

Independent check (`local_verification/stat_checks.py`). I reimplemented the estimator and bootstrap with `scipy.stats.spearmanr`, using the same seed.

| Synthetic layout | Observed = reference | CI = reference | CI width | Zero width |
|---|---|---|---|---|
| 8/topic, noise 0.05 / 0.30 | yes / yes | yes / yes | 0.0048 / 0.0672 | no |
| 4/topic, noise 0.05 / 0.30 | yes / yes | yes / yes | 0.0054 / 0.0686 | no |
| 2/topic (former fallback), 0.05 / 0.30 | yes / yes | yes / yes | 0.0076 / 0.0449 | no |

- Agreement is exact to below 1e-12.
- Clustering is effective. Under topic-level session drift, the topic-clustered CI was 0.473 wide, against 0.212 for record-level resampling.
- Results are deterministic for a fixed seed.

## Objective 2 — Frozen protocol: **UNCHANGED**

- `ACCEPTANCE_CRITERIA`, `CONTRASTS`, `N_ITERATIONS`, `PILOT_N_RECORDS` and `DIRECTION_MODES` are identical to `8aa5508`.
- `N_BOOTSTRAP` = 2000 (frozen `t011/spec.py`).
- The projection threshold is still 0.90.
- `analysis_spec.json` and `metrics_and_acceptance_criteria.json` have not changed since `8aa5508`.
- The only change to `AGGREGATION_RULES` is two descriptive keys added under `projection_identical_sample` (`observed_statistic`, `bootstrap`). They are written and attributed in `R1N1_ESTIMAND_CLARIFICATION.md`. They restore the frozen paired-projection definition rather than altering it.

Undefined correlations and invalid replicates: see R2-F4. They are handled without error, but silently. For genuine data this is not material, because activations are checked to be finite at load time (`activations.assert_activation_tensor`).

## Objective 3 — F4 closure: **NOT RESOLVED** (R2-F1)

`local_verification/f4_checks.py` runs the real `command closeout` CLI as a subprocess against synthetic sealed artifacts and a temporary ledger.

- 27 cases in total.
- 12 were refused correctly: tamper after seal, missing seal, n_bootstrap 16, analyze SHA mismatch, monitor app mismatch, unverified termination, retrieve launch_id mismatch, activations_root mismatch, missing billing, empty source, negative cost, and the valid control (accepted, as expected).
- **15 were accepted that should have been refused:**

| Class | Accepted cases |
|---|---|
| Missing identifiers | launch execution SHA absent; retrieve execution SHA absent; `n_bootstrap` absent; monitor and stop-evidence app_id absent; analyze `activations_root` absent |
| Synthetic analysis / failed upstream | `analyze.synthetic=true`; `analyze.ok=false`; `retrieve.ok=false`; `retrieve.genuine_artifacts=false` |
| Inconsistent execution SHAs | session A = `e0dce79`, session B = a different SHA (passes because one matches) |
| GPU-execution detection bypass | `launch.ok=false` with app_id; app_id only as nested `launch_id`. Both set `gpu_jobs_executed=false`, which skips consistency, billing and the ledger append entirely |
| Invalid billing | `measured_usd="inf"` (written to ledger as `inf`); `measured_usd=true` (written as 1.0); billing for a different app_id |

There is also a dead check. Production `analyze` output (`lifecycle.py:677-697`) contains no `execution_sha`, so the analyze-vs-launch SHA comparison can never fire on genuine output.

## Objective 4 — Stage-hash sealing vs archived artifacts: **NOT ACHIEVED** (R2-F2)

- The archived `launch.json`, `monitor.json` and `retrieve.json` match the git-committed `paired_extraction/artifact_hashes.json` from `530dab1`. They have not changed since. That is a valid seal.
- `closeout` ignores that seal. It requires an in-directory `stage_hashes.json`, which:
  - is written only by `write_stage_artifact`;
  - is never called by the production CLI (`command.py:653-724` only prints JSON) and is called only by the mock path;
  - does not exist in the archive.
- A genuine closeout would therefore have to create `stage_hashes.json` after the fact, which is the original F4 tautology.
- Demonstrated on byte copies:
  - Genuine launch/monitor/retrieve, sealed after the fact, plus a **synthetic** analyze was accepted (`analyze_synthetic=true` recorded). This required adding a `source` field to the archived billing record.
  - The archived `billing_post_run.json` on its own is refused, because it has no `source` field.
- No historical file was modified.

## Objective 5 — Ledger and expenditure: **DEFICIENT** (R2-F3)

**The `T011-R2-C-test` $0.50 row**
- It matches no Modal billing object.
- It did not come from the current pytest test, which seeds and monkeypatches a temporary ledger.
- Its origin cannot be determined from the repository.
- It entered the local `results/budget_ledger.json`, which is gitignored, and was copied into `expenditure_separation.json`.
- Consumed sum: 28.6590622 = 27.9204842 (preserved original) + 0.238578 (T011-R2-B measured) + **0.5 (spurious)**.

**Stale totals.** `expenditure_separation_report` reads only the pre-run monthly exports (`expenditure.py:442`). It ignores `*_post_run.json`.

| Quantity | Recorded | Recomputed from archived billing |
|---|---|---|
| T011-R2 attributable | $0.00 (0 objects) | **$0.238578** (`ap-LsK2EjM5lqXNLPb3Jz3zK1`) |
| T011 family | $12.191959 | **$12.43054** (16 objects) |
| All-workspace unique | $34.791105 | **$35.029683** (49 objects) |

The dual-gate helpers use the same archive, so any future gate would under-count T011-R2 spend.

## Objective 6 — Activation integrity and authorization: **VERIFIED (with reporting limits)**

- **Committed `retrieve.json`:**
  - 120 activation hashes per session;
  - `execution_sha=e0dce79` for both sessions;
  - `extractor_kind=path_c_remote`;
  - `launch_id` matches launch.
- **Isolation:** distinct `container_id`s and `model_init_id`s, which match `activation_integrity.json`.
- **Termination and billing:** `monitor.json` shows `verified_termination=true` and `STOPPED`. The app_id matches launch and billing.
- **Reporting limits:**
  - `activation_integrity.json` itself is reported, not reproduced. The tensors are local and correctly gitignored.
  - It was generated from a dirty tree (R2-F6).
- **Authorization:**
  - `GPU_EXECUTION_AUTHORIZED = False` (`spec.py:75`).
  - All three T011-R2 entries in `configs/authorizations.toml` are `disabled = true`, `status = "disabled"`.

## Findings

| ID | Severity | Class | Blocks | Summary |
|---|---|---|---|---|
| R2-F1 | Major | Engineering / administrative | Closeout | Closeout consistency is conditional on fields being present. 15/27 adversarial cases are accepted: missing IDs, synthetic or failed upstream stages, inconsistent SHAs, GPU-detection bypass, and inf/bool/unbound billing. |
| R2-F2 | Major | Engineering / administrative | Closeout | Stage seals are never written by the production CLI and are absent from the archive. Closeout cannot bind to the git-committed `530dab1` seal, so a genuine closeout would have to seal after the fact. |
| R2-F3 | Major | Administrative | Closeout | A spurious $0.50 `T011-R2-C-test` ledger row, and stale pre-run expenditure totals (T011-R2 recorded $0 vs $0.238578 billed). |
| R2-F4 | Minor | Statistical, not material | — | Undefined correlations and invalid replicates are dropped silently (median of 7 iterations; 719/2000 replicates dropped; decision still issued; NaN rows dropped while n=120 is reported). Unreachable with finite activations. Should resolve to inconclusive and be reported. |
| R2-F5 | Minor | Provenance | Analysis condition | Analyze output records no analysis code SHA or execution SHA. Analyze verifies hashes against the local checkpoint binding, not the committed manifest. `integrity.py` is not wired into analyze. |
| R2-F6 | Minor | Administrative | — | `closeout_correction` evidence was generated from a dirty tree, and `activation_integrity.json` points to a local absolute path. |
| R2-F7 | Advisory | Administrative | — | `paired_extraction/artifact_hashes.json` contains a self-entry that cannot match. Eight later files (post-run billing exports, audit files) are git-committed but not listed in that seal. |
| R2-F8 | Advisory | Administrative | — | The observed runtime image ID (`im-OSpoy…`) differs from the pin (`im-9L567…`). Runtime pins (L40S, torch 2.6.0+cu124, checkpoint hash) were verified; image lineage should be recorded. |
| R2-F9 | Advisory | Engineering | — | The in-directory seal can be rewritten together with the artifact, and tamper-plus-reseal was accepted. The git commit is the operative seal. Also, the T011-R1 CPU authorization is still `active` ($30, expires 2026-12-31). |

Carried from IER-01-R1 (not re-litigated): R1-N2 (`max_inputs=1` deprecation) was still observed at launch.

## Required before closeout can be approved
1. **R2-F1:**
   - Make every consistency field mandatory: execution SHA in launch, both retrieve sessions and analyze; `n_bootstrap`; monitor app_id; `activations_root`.
   - Refuse `synthetic`, non-genuine, `ok=false` or failed stages.
   - Require all session SHAs to equal launch.
   - Derive `gpu_jobs_executed` from a recorded app_id under either key, independent of `ok`.
   - Bind billing to the launch app_id.
   - Reject non-finite and boolean costs.
2. **R2-F2:** Seal launch/monitor/retrieve against the committed `530dab1` `artifact_hashes.json` (verified at HEAD via git). Have `analyze` write and seal its own output at run time.
3. **R2-F3:**
   - Remove the `T011-R2-C-test` row with an attributed correction.
   - Regenerate expenditure from all archived billing exports, including post-run ($0.238578 T011-R2; $12.43054 family).
   - Record measured cost for T011-R2-B.

The archived evidence was not modified, and no production code was changed.
