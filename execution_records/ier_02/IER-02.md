# IER-02 — Independent T012-C Review

| Item | Value |
|---|---|
| Audit commit | `45455d89bbf69eccc61e949a8c04e3d4fd4645b5` |
| Scope | T012-C corrected analysis (`analysis_corrected.py`, `inference.py`, `confounds.py`, `verify_integrity.py`, `execute_t012_c.py`) and the T012-B production records it reuses |
| Mode | Read-only. $0. No Modal or GPU. **No genuine statistics recomputed.** All statistical checks use synthetic data or the repository's own smoke fixtures. |
| CI | Run 50519970588 at the audit commit: success (897 passed, 8 skipped) |
| Framing | All T012-C analyses are post-result and therefore **exploratory**. Technical success does not depend on a positive association. |

## Verdict

- **T012-C is not ready.** Do not authorize the paid CPU run at `45455d8`.
- The **6 Major findings (F1–F6) are blocking**.
- **T012-B technical router visibility is verified**, and it stands independently of any association result:
  - 120 records × 24 sites;
  - activation co-verification 120/120;
  - non-mock extractor;
  - CPU app termination verified.
- **The T012-B association claim is not established.** As executed, Holm rejected 0/3. The post-hoc pseudo-p patch is correctly retired.

## Blocking defects (Major)

| ID | Area | Defect | Evidence |
|---|---|---|---|
| F1 | Contrast-specific sample masks | `_pair_arrays_for_contrast` uses **all records for every contrast**. `relaxation_versus_calmness` therefore includes the 60 desperation and frustration records in 3 of the 9 Holm tests. The canonical `contrast_mask_and_labels` is never used in T012. | Smoke run: all 9 primary tests use 168 rows; the relaxation-vs-calmness mask implies 84. Synthetic signal confined to off-contrast records: the T012-C test rejects **87.5%**, the masked test **9.5%**. |
| F2 | Confounder adjustment | Prespecified controls (topic, recurrence depth, lexical, semantic, previous routing) are computed as side reports. **The Holm decision uses only the unadjusted pooled statistic** across t and topics. Specific gaps: lexical TF-IDF is skipped silently when texts are absent, and the production payload carries no texts; "semantic non-affect" directions are the top PCs and are not orthogonalized to the affect directions; recurrence depth is only a sign-consistency summary. | Null within t, with a shared depth trend: **13%** false rejection. Null within topic, with a topic link: **28%**. Lexical result `texts_unavailable` while `ok=true`. |
| F3 | Null calibration | Bootstrap p = 2·min(P*(ρ*≤0), P*(ρ*≥0)) inverts the percentile CI. It is not a null distribution, yet it is labelled `under_H0`. With 15 clusters it is anti-conservative. Negative controls are not matched to the primary: the "shuffle within topic" permutes individual rows and so breaks t-alignment; the random, covariance-matched and semantic directions come from iteration-averaged states and use one direction for all t, whereas the primary uses a per-t direction. | Pure null: **7.7% ± 1.5%** at nominal 5%. Under the depth confound the row-shuffle control rejects 5% while the primary rejects 13%, so the control cannot detect the confound. A within-topic permutation of whole record trajectories is calibrated: **5.0% / 7.0% / 6.0%** (pure null / depth / topic). |
| F4 | Protocol chronology and claims | The protocol content was pre-registered in git at `b9457e3` (16:30:28 UTC, 25 min before the analysis launched at 16:55:13). But `protocol_archive.json`, `gates_report.json` and `authorized_branch_isolated.json` were **rewritten after the result** at `4b523e2`; the archive was re-stamped 17:06:02 and still asserts `archived_before_genuine_analysis`. The T012-C chronology check passes on a self-declared flag: the launch timestamp is `null`, and the protocol timestamp it read (17:28:56) is in no committed version. `T012_B_ASSOCIATION_CLAIM_STATUS.md` presents T012-C as the route to "corrected positive-association claims", although T012-C is post-result. The production `REPORT.md` still asserts `holm_rejected_any_layer: true`. | `admin_checks_output.json` → `chronology`, `seals`. Archive content is identical to `b9457e3` apart from the timestamp. |
| F5 | Raw artifact integrity | The post-hoc-patched analyze is stored as `routing_analysis/retrieved/analyze.json` and `statistical_results.json`. The original's seal was first committed at `45455d8`; it is a re-fetch, not an at-retrieve seal, so `hash_matches_seal` is tautological. `original_holm_rejected_any_layer` is **inverted**: it reports 1 while the file says `false`. The production seal mismatches 3 committed files (it holds their `b9457e3` hashes) and lists 2 `monitor.log` files that were never committed. No per-record hash manifest exists for the routing traces being reused. The loaders verify no hashes, record count, ID set, topics or finiteness. | Smoke run with 19 of 24 records: `ok=true`. With topics missing, the analysis collapses to **1 bootstrap cluster**. |
| F6 | Executable Modal readiness | **No T012-C Modal app or worker exists.** The only CPU worker (`modal_jobs/t012_b_cpu_analysis.py`) hardcodes the T012-B `analyze_from_directories`. The payload template lacks texts. There is no authorization entry, launch, monitor, billing or termination/seal path for `routerinterp-t012-c-cpu-corrected-analysis`. | `execute_t012_c.py` only writes a JSON template. Runtime is not a blocker: about 3 s per 840-row test at B=2000, about 14 min single-threaded in total, against a 3,600 s timeout. |

## Mandatory corrections — blocking (before any paid T012-C run)

All of these are post-result changes, so they need a written, attributed amendment, and the results they produce remain exploratory.

1. **Masks (F1).** Apply `contrast_mask_and_labels` to every per-contrast computation: primary, adjustments, temporal diagnostics and controls. Assert 60 records for relaxation-vs-calmness and 120 for the two other-affect contrasts.
2. **Matched null (F3).** Feed Holm with p-values from a within-topic permutation of whole record trajectories, with t kept aligned and at least 2,000 permutations. Keep the cluster-bootstrap CI as descriptive only. Rebuild the shuffle control on the same permutation scheme. Generate the random, covariance-matched and semantic control directions per iteration, the same way the primary is built.
3. **Adjustment (F2).** Pre-declare the adjusted estimand: depth via within-t stratification or t indicators; topic via the within-topic permutation; previous routing and lexical PCs residualized from both X and Y. Load texts from the frozen pilot catalog and **fail closed** if they are missing. Orthogonalize the semantic controls against all frozen affect directions and report the maximum |cos|. Report adjusted and unadjusted results side by side.
4. **Claims and chronology (F4).**
   - Label T012-C exploratory in the amendment, `CLAIM_BOUNDARIES` and the outputs.
   - Remove the "corrected positive-association claims" route.
   - Add an attributed supersession notice next to the production `REPORT.md`/`summary.json` stating that the T012-B association claim is withdrawn and not established.
   - Treat `b9457e3` as the authoritative pre-registration, and make the archive writer refuse to overwrite.
   - The chronology check must compare the archive's commit time with `launched_at_unix` and fail when either is missing.
5. **Integrity (F5).**
   - Fix the inverted field.
   - Mark the original seal as a post-hoc re-fetch, with its source and time.
   - Flag the patched files as post-hoc-modified.
   - Before reuse, build and commit a per-record manifest (routing JSON and `.npy`) of the volume traces, with no GPU, and verify it inside the worker.
   - Loaders must assert 120 records, the ID set equal to the pilot catalog, topics and categories taken from the catalog, and finite values.
6. **Modal (F6).**
   - Implement a T012-C worker and launcher that calls `analyze_corrected_from_directories` with `texts` and `activations_dir`.
   - Add an authorization entry, detached launch, watchdog, verified termination, app-ID billing and output sealing, mirroring T012-B.
   - Launch only from a commit with green CI.

## Mandatory corrections — non-blocking (before T012 closeout)

| ID | Severity | Defect → correction |
|---|---|---|
| F7 | Minor | **Expenditure mis-attributed.** The recorded T012-B total of $0.156449 includes two T011-R2 CPU rows ($0.017975). The correct T012-B total is **$0.138474** (GPU $0.11627 over 3 attempts; CPU $0.022204). Billing was fetched 9 minutes after the run, using a same-day daily interval, and the CPU app had no billing rows at retrieve. Re-fetch after the billing day closes, correct the totals, and record T012 spend in the project ledger and authorization registry (currently code flags only). |
| F8 | Minor | **Process.** The paid runs launched from `e9abd67`, `1a6b232`, `8040275` and `268d0bd`, none of which ever had a CI run. CI at the archive commit `4b523e2` failed on lint before the tests ran. The T012-C prep evidence came from a dirty tree. Record these as deviations. |

## Optional improvements

- **F9 (Minor).** Derive bootstrap seeds by hashing (key, stream). Currently 9 seeds are shared across tests, and the per-t seeds omit the contrast.
- **F10 (Advisory).**
  - Discriminant-pattern cosine is computed on uncentered mean-mass profiles at iter1 only, so it sits near 0.99 by construction (9/9 fail). Baseline-centered profiles over the t+1 window would be informative.
  - The "same-iteration" diagnostic pairs routing that precedes the state. Rename it.
- **F11 (Advisory).** A signed projection against an unsigned TVD can miss symmetric effects. Any |X| variant is exploratory only.
- Parallelize across the 9 keys; 8 cores are allocated but the work is single-threaded.

## Verified

- **Holm–Bonferroni** implementation is correct (step-down, monotone, capped at 1).
- **Pseudo-p retirement** is documented.
- **Original analyze** reports `n_rejected_holm = 0`.
- **Spec and protocol:** `t012/spec.py` is unchanged from `b9457e3` to the audit commit, and the protocol content is unchanged apart from its timestamp.
- **Billing coverage:** every launch app is billed, and every billed T012 app has a launch record.
- **T012-C prep spend** is $0.
- **Authorization flags:** GPU and CPU flags are off.

## Synthetic calibration (`local_verification/stat_sims.py`)

Design: 15 topics × 8 records × 7 t = 840 rows, using the repository's own `topic_clustered_tie_aware_inference` (B=500 per test) and α = 0.05.

| Scenario | T012-C primary | Row-shuffle control | Trajectory permutation | Masked |
|---|---|---|---|---|
| Pure null (300 sims) | 7.7% | 7.0% | 5.0% | — |
| Depth confound, null within t (200) | 13.0% | 5.0% | 7.0% | — |
| Topic confound, null within topic (200) | 28.0% | — | 6.0% | — |
| Signal only off-contrast (200) | 87.5% | — | — | 9.5% |
