# Independent Engineering Readiness Audit — IPR-03-R2 production paths

| Item | Value |
| --- | --- |
| Repository | `heyronith/routerinterp` |
| Audited commit | `40458798517c9cdd65b46ab3504439a27669ed75` (IPR-03-R2; parent `f57c5cd` IPR-03-R1) |
| Scope | Production CPU path (`modal_jobs/ipr03_r2_cpu_analysis.py` → `ipr03_r2/cpu_worker.py` → `nine_contrast.py`, `residual_direction.py`, `ipr03_r1/lexical_controls.py`) and production GPU path (`modal_jobs/ipr03_r2_gpu_engineering.py` → `ipr03_r2/gpu_worker.py` → `engineering_p2.py`, `bf16_realization.py`), traced against every IPR-03 acceptance criterion (AC1.1–AC3.6, P2-F1, P2-F2, F8). |
| Mode | Read-only. $0. No Modal calls; no repository writes. Tests ran on an exported copy using synthetic inputs and mock models. Completion reports, `FINDING_MATRIX.json` and green CI were **not** accepted as evidence. |

## Verdict

**NOT READY FOR PRODUCTION.** There are **9 production blockers (B1–B9)**.

- **Neither production path can produce a valid result.**
  - **CPU worker.** It rejects itself on every fresh authorized run. With both self-rejections bypassed, it still omits required directions and cannot finish within its timeout.
  - **GPU pretrained branch.** It performs **no model forward pass** and returns hard-coded quantities.
- **Authorization does not propagate.** A correctly authorized launch would start a paid container whose worker then refuses to run.
- **Executable tests.** The 26 tests in `test_ipr03_r2_readiness.py` all **fail** at this commit, each for its intended reason.
- **Why CI is green.** The repository's own suite (`tests/test_ipr03_r2.py`, 15 tests) never executes a successful production CPU or GPU worker run. It covers only refusal paths, missing-input failure and synthetic mode.

## Blockers

| ID | Blocker | IPR-03 criteria blocked |
| --- | --- | --- |
| B1 | GPU pretrained branch runs no forward pass. It perturbs `torch.zeros`, measures no routing, and the model loader is unreachable on Modal. | P2-F1, P2-F2, AC3.2 (realized-δ matching) |
| B2 | Hard-coded experimental outputs in production modules. | P2-F1, P2-F2, AC1.1, AC1.3, AC3.5 |
| B3 | CPU worker rejects itself: the runtime gate always fails, and the fresh-run checkpoint check always fails. | All CPU ACs (AC1.2–AC2.4) |
| B4 | Runtime is infeasible as implemented. Work is single-threaded, the label-independent residualizer is refit on every permutation, and the cost model's own projection is 4.46× the timeout. | F8(i), AC1.2, AC2.1 |
| B5 | Direction exports are incomplete: no primary residualized directions, discriminant families missing, relaxation-vs-calmness never computed, the secondary target not saved, and pins drifted. | AC1.2, AC1.4, AC2.1–AC2.4 |
| B6 | Lexical-control ensemble is invalid: 32 near-copies of the class direction, a silent random fallback, and a placeholder hash in the lock. | AC1.3, AC3.2 |
| B7 | Authorization propagation and launch lifecycle are broken. | F8(ii–iii), governance |
| B8 | Input integrity is absent. Inputs are not bound to committed activation or text manifests, and contaminated or misaligned inputs are accepted. | AC1.4, AC2.1, F7 |
| B9 | F-N2 lock and enforcement are not executable as locked: placeholder ensemble hash, self-hash only, optional enforcement, an inverted pattern metric, and word-level instead of token-level identity. | AC3.2–AC3.6 |

## Trace against IPR-03 acceptance criteria

| Criterion | Status at `4045879` | Evidence |
| --- | --- | --- |
| AC1.1 CI-based flags | **Implemented** in `run_single_contrast`, but only reachable after bypassing B3 | `nine_contrast.py:180–181` |
| AC1.2 Residualized directions for **desperation and relaxation vs other affect**, t∈{0…5} | **Not met.** The primaries are never computed in production; only the nine pairwise or other contrasts run. | `cpu_worker.py:92–103`; `nine_contrast.py:210`; test AT5a |
| AC1.3 ≥32 lexical-control directions | **Not met** (B6) | `lexical_controls.py:21–41, 56–63`; AT6a/b |
| AC1.4 Frozen with SHA-256 before T013 | **Not met.** Artifacts are written only after a worker run that cannot complete (B3), and the lock carries a placeholder hash. | `execute_prep.py:221` |
| AC2.1 Nine contrasts, same pins | **Partially met.** The code exists, but: n_bootstrap defaults to 200 against the frozen 2,000; residualized *probe* is not reported; the run cannot complete (B3, B4). | `cpu_worker.py:99`; AT5d |
| AC2.2 Discriminant directions: calmness, frustration, anxiety, fear | **Not met.** Only `fear_versus_other_affect` yields a family direction. The calmness branch is a `pass`. Frustration, anxiety and calmness are never selected. | `nine_contrast.py:267–309`; AT5b |
| AC2.3 Mechanical narrowing | **Defective.** `relaxation_versus_calmness` is not computed in production, so relaxation is always narrowed by default. The evaluation uses the first iteration (0), not the selected intervention iteration. | `nine_contrast.py:322–341`; AT5c |
| AC2.4 Cosine matrix and orthogonal target | **Not met.** The matrix is computed at iteration 0 from pairwise directions only. The secondary target is `None` in production, and when it exists only its hash is kept, not the vector. | `nine_contrast.py:279–319`; `analysis_cpu.py:152–177` |
| AC3.1 Token policy | **Locked** (`last_story_token`) | `ipr03_r1/spec.py` |
| AC3.2 Magnitude rule incl. lexical ensemble, realized-δ matching | **Not executable.** The lexical ensemble hash is `"b"*64`. No code computes the rule on intervention data. | `fn2_lock.json`; `execute_prep.py:221` |
| AC3.3 Pattern rule vs natural contrast | **Not met.** The metric rewards similarity to the discriminant and never uses a natural contrast. `magnitude_vs_pattern_distinct: True` is hard-coded. | `fn2_ops.py:113–156`; AT9c |
| AC3.4 Topic- and last-token-identity matching | **Defective.** Identity is the last whitespace word (`"rope."` ≠ `"."`), not the model's last token. | `fn2_ops.py:19–24` |
| AC3.5 Decision table | **Labels only.** Outcomes are caller-supplied strings with no computable thresholds. | `fn2_ops.py:159–201` |
| AC3.6 Load by hash; CI fails if missing or altered | **Not met.** The hash is self-referential, so an altered and resealed lock passes. No hash is pinned in code. Enforcement is optional in the worker. | `fn2_lock.py:136–165`; `cpu_worker.py:66–67`; AT9a/b/d |
| P2-F1 Expert-targeted positive control on the pretrained model | **Not met** (B1, B2) | `gpu_worker.py:50–104`; `engineering_p2.py:95–102` |
| P2-F2 Realized δ per intervention | **Not met.** The primitive is correct, but it is applied to a zero vector instead of model states. | `gpu_worker.py:71, 80` |
| F8(i) Full-size benchmark ≤ 50% of timeout | **Not met** (B4) | `cost_model.py:60`; bench |
| F8(ii)/(iii) Checkpoints, resume, failure artifacts | **Defective / missing.** Checkpointing causes self-rejection (B3). The R2 launch path has no monitor. | B3, B7 |

## Blocker details and acceptance tests

Each acceptance test (AT) named below is implemented in `test_ipr03_r2_readiness.py`. All of them currently fail.

### B1 — GPU pretrained branch performs no forward pass

**Evidence** (`ipr03_r2/gpu_worker.py`):
- **Lines 58–67:** the model comes from `payload["model_factory"]`, a callable that must live in the caller's process. No production code builds one, and `spawn(payload)` cannot carry a usable loader for the Path-C runtime.
- **Line 71:** the "state" perturbed is `torch.zeros(dim, dtype=bfloat16)`.
- **Line 80:** P2-F2 realization is measured on that zero vector. A dose that passes there (realized/requested 0.9996, cosine 1.000) realizes **0.0 / 0.0** on a state of magnitude 30 (`audit_tests_output.json → gpu_9`).
- **Lines 94–101:** reinjection and A–D values are fabricated (see B2).
- **No model execution:** no routing hooks, no Path-C runtime, no checkpoint verification, and no prompts.
- **Image** (`ipr03_r2_gpu_engineering.py:77–94`): debian-slim + torch only. It does not use the validated Path-C GPU image or the weight-verification path.
- **Cost model:** it projects 792 forwards × 8 s = **6,336 s, which is 1.76× the 3,600 s GPU timeout.** The worker computes this figure but never gates on it.

**Required:** Run the Path-C model from the volume, with checkpoint hash verification, over ≥ 8 prompts × ≥ 3 doses × (1 + ≥ 32 isotropic controls matched on realized norm). Measure routing at layers 8–10 at t+1. Compute B−C, D−A, the interaction term and reinjection survival from hooks. Fit runtime within the GPU timeout.

**Acceptance tests:**
- **AT1:** with an instrumented model fixture, forwards ≥ 8×3×33, and every reported quantity derives from hook outputs.
- **AT2:** an authorized worker refuses `use_pretrained=False`.
- **Additional:** an engineering-fixture run (tiny random Huginn) must produce different A–D results when the model weights change.

### B2 — Hard-coded experimental outputs in production modules

| Location | Hard-coded value |
| --- | --- |
| `gpu_worker.py:98–101` | `expert_mass` defaults to `{"A":0.1,"B":0.2,"C":0.12,"D":0.18}` when not supplied, so B−C, D−A and the interaction are constants |
| `gpu_worker.py:94–97` | reinjection "post" norm = realized × **0.9**, so survival is always 0.90 |
| `engineering_p2.py:95–102` | P2-F1 "effect" = `0.15 × dose`, controls = `0.02·N(0,1)`, CI built on fabricated prompt effects. `ci_excludes_0` is true for every dose by construction. This is the branch an **authorized** worker runs when `use_pretrained` is false (`gpu_worker.py:105–114`), and `engineering_smoke.json` / `FINDING_MATRIX` cite it as "synthetic_validated" P2-F1 |
| `nine_contrast.py:346` | `f9_lexical_specificity = "not_met"` regardless of results |
| `execute_prep.py:221` → `fn2_lock.json` | lexical-control `ensemble_sha256 = "b"*64` |
| `fn2_ops.py:155, 200` | `magnitude_vs_pattern_distinct: True` and the router-logit control status are string literals |
| `execute_prep.py:114` | F3 recorded as `empirically_verified: True`, although no genuine data was used |

**Acceptance tests:**
- **AT2b:** a static scan of production modules finds none of these literals.
- **Mutation test:** two runs with different inputs give different engineering outputs.
- **Records:** `FINDING_MATRIX` statuses must reference genuine-run artifacts by hash.

### B3 — CPU worker rejects itself on every authorized fresh run

**Evidence:**
- **Runtime gate** (`cpu_worker.py:79–86`): the gate projects `estimate_cpu_analysis_cost()` for the **full fixed workload**, whatever was submitted. That projection is 32,091 s, 4.46× the timeout, so the gate always raises: `runtime projection exceeds 50% timeout`.
- **Checkpoint check:** with the gate disabled, the worker writes a `__start__` chunk (`cpu_worker.py:87–91`). `run_nine_contrast_pipeline` then finds a non-empty manifest and calls `authorized_resume_only(False)` (`nine_contrast.py:223–227`; `infrastructure.py:107–113`). The result is `checkpoint resume requires explicit authorization flag`.
- **Only full bypass completes:** the worker finishes only with `require_runtime_gate=False` **and** `resume_authorized=True` (`audit_tests_output.json → cpu_1/2/3`).

**Acceptance tests:**
- **AT3a:** an authorized fresh run on a small valid payload completes. The gate must use the submitted workload and measured rates.
- **AT3b:** a fresh run without the resume flag completes. Resume authorization is required only when chunks from a prior run exist, and `__start__` is excluded.

### B4 — Runtime infeasible as implemented

**Evidence:**
- **The cost model assumes parallelism the code lacks.** `cost_model.py:60` divides compute by 8 cores × 0.6, but nothing in the pipeline is parallel: plain `for` loops (`nine_contrast.py:240–265`) and a single-process permutation loop (`residual_direction.py:193–209`). The CPU image sets `OMP/OPENBLAS/MKL_NUM_THREADS=1`.
- **Measured single-thread rates** (synthetic data at production dimensions, d=1,536; `bench_output.json`):
  - One permutation refit at n=240 takes **1.24 s**.
  - One nested contrast unit (`run_single_contrast`, n=240, 200 bootstraps) **did not finish within 1,200 s**.
- **Implied totals:**
  - Permutations, approximately 11,200 × 1.24 s plus about 1,400 at n=720 (time estimated): **about 5.3 h**.
  - The 63 nested units: **at least 21 h**.
  - Against the 7,200 s timeout, that is **more than 13×**. Even perfect 8-way parallelism exceeds the 50% gate.
- **Avoidable waste:** the TF-IDF-PC residualizer depends only on texts and features, not on labels, yet it is refit on every permutation, along with a 32-replicate bootstrap.

**Required:**
- Cache the per-fold residualizer across permutations.
- Drop the bootstrap inside permutations.
- Parallelize over (contrast, iteration) chunks.
- Benchmark on target hardware at full size, with projected wall time ≤ 50% of the timeout.

**Acceptance tests:**
- The residualizer is called exactly `n_outer_folds` times per contrast-iteration, independent of `n_permutations` (verified with a call-counting spy).
- A pool of N workers is used.
- A committed target-hardware benchmark artifact feeds the gate.

### B5 — Direction exports incomplete; pins drift

**Evidence:**
- **Primaries missing:** `desperation_versus_other_affect` and `relaxation_versus_other_affect` are never run in production (AC1.2).
- **Discriminant families:** loop 1 (`nine_contrast.py:267–276`) is dead code. Loop 2 (`:291–309`) can select only `fear`, because `cand.startswith(family)` is false for `desperation_versus_frustration` and `relaxation_versus_anxiety`. Calmness, frustration and anxiety are absent.
- **Relaxation vs calmness:** it is not in `MISSING_CONTRASTS`, and only the *smoke* function attaches it (`:461–472`). Production relaxation narrowing therefore defaults to "low-arousal positive affect".
- **Secondary target:** it requires both "desperation" and "relaxation" entries, and only its hash would be stored (`analysis_cpu.py:160–176`).
- **Iteration choice:** the cosine matrix and narrowing use iteration 0, not the selected intervention iteration.
- **Bootstrap pins:** the default is n_bootstrap = 200 (`cpu_worker.py:99`) against the frozen 2,000.

**Acceptance tests:**
- **AT5a–c:** exported `.npy` files with hashes must exist for:
  - both primaries;
  - `{calmness, frustration, anxiety, fear}_versus_other_affect` at every analysed iteration;
  - `relaxation_versus_calmness`;
  - the orthogonal target **vector**.
- **AT5d:** the default n_bootstrap equals `STAT_PINS["n_bootstrap"]`.
- **Iteration choice:** narrowing and the cosine matrix take `selected_iteration` from the payload and refuse when it is absent.

### B6 — Lexical-control ensemble invalid

**Evidence:**
- **Ensemble construction:**
  - `_tfidf_score_direction` is deterministic. The seed is used only in the fallback, so all 32 controls share one TF-IDF-split direction.
  - Each control is then blended as `0.7·d + 0.3·(bootstrap of the class difference-of-means)` (`lexical_controls.py:56–67`).
  - On tie-free synthetic texts, pairwise cosine is **0.962–0.977**, and cosine with the class (affect) direction is **0.909–0.932** (`lexical_check_output.json`). The controls are copies of the target.
- **Ties trigger a silent random split:** when TF-IDF scores tie, the median split is all-True and a **random** split is substituted without warning (`:39–40`).
- **Production inputs are wrong:**
  - Labels pool desperation **and** relaxation, which have opposite valence, against everything else.
  - Features come from iteration 0 only (`cpu_worker.py:104–118`).
  - AC1.3 requires construct-specific controls predicting lexical score **within category**.

**Acceptance tests:**
- **AT6a:** with tie-free texts, the median pairwise |cos| is < 0.5, and the median |cos| with the class direction is < 0.5.
- **AT6b:** tied scores raise an error.
- **Ensemble scope:** one ensemble per construct and per selected iteration.
- **Lock binding:** the lock's `ensemble_sha256` equals the produced ensemble.

### B7 — Authorization propagation and launch lifecycle

**Evidence:**
- **Launcher vs worker mismatch:**
  - The launchers call `require_*_authorized()`, which checks code flags only. It accepts **IPR-03-R1** flags as an alternative and checks no environment (`authorization.py:122–145`).
  - The workers call `*_permitted()`, which requires the R2 flags **and** `IPR03_R2_PAID_EXECUTE=1` plus a task env var **inside the container** (`:78–102`).
  - The Modal functions set only `ROUTERINTERP_ROOT` (`ipr03_r2_gpu_engineering.py:116`, `ipr03_r2_cpu_analysis.py:120`), and no Secret is attached.
  - Result: an authorized launch creates a billed container whose worker raises `authorization flags not set`.
- **Cross-task launch:** R1 authorization alone launches R2. `modal_jobs/ipr03_r1_gpu_engineering.py:16–25` delegates to the R2 launcher (AT7a/b).
- **Resource controls not applied:** `function_kwargs_from_spec(...)` is computed (`:107`, `:112`) but never passed to `app.function(...)`. So `single_use_containers`, `max_containers=1`, `startup_timeout` and `scaledown_window` are not set (AT7c).
- **No R2 lifecycle:** there is no ledger reservation or authorization-registry check at launch, and no monitor, watchdog, verified termination (`stop_and_verify`), billing capture or output retrieval (AT7d). The IER-01 lifecycle exists for T011-R2/T012 but is not used here.

**Acceptance tests:**
- **AT7a:** for every combination of flags and env, launcher permitted ⇔ worker permitted under the env the Modal function actually sets.
- **AT7b:** R1 flags cannot launch R2.
- **AT7c:** registration carries `**function_kwargs_from_spec(spec)`.
- **AT7d:** the launch path persists app ID, monitor result, `stop_and_verify` and billing artifacts, verified with mocked Modal objects.

### B8 — Input integrity absent

**Evidence:**
- **`verify_input_integrity` checks presence and lengths only** (`cpu_worker.py:31–48`). It accepts all of the following (AT8, `audit_tests_output.json → cpu_4`):
  - texts misaligned with records;
  - records marked `partition="test"`;
  - NaN features;
  - duplicate record IDs.
- **Activations have no loader.** They must be inlined in the payload. The worker never binds them to committed T011/T011-R1 activation hashes or text hashes.
- **Wrong volume:** the mounted volume (`routerinterp-models`) is not where the discovery activations live.
- **Neutral contamination:** `NEUTRAL_ALIASES` includes `denoising_neutral`, so the "primary_neutral" contrasts absorb denoising records if they are supplied (`contrasts.py:21`; AT8b).
- **Provenance ignored:** session-provenance `ok` is computed but never gates (`nine_contrast.py:208`).

**Acceptance tests:**
- **AT8:** all four mutations raise `PreflightError`.
- **AT8b:** denoising neutrals are excluded.
- **Manifest binding:** inputs are loaded from a committed manifest (record ID, text SHA-256 and activation SHA-256 per record and iteration). The worker refuses any mismatch, any non-discovery partition, and category counts ≠ 120.

### B9 — F-N2 lock and enforcement not executable as locked

**Evidence:**
- **Placeholder hash:** the lock references `ensemble_sha256 = "b"*64`.
- **Self-referential hash:** `lock_sha256` is computed over the lock itself (`fn2_lock.py:136–137`). An altered lock with a recomputed hash is accepted (AT9b). No hash is pinned in code.
- **Optional enforcement:** the worker enforces the lock only if `fn2_lock_path` is supplied (`cpu_worker.py:66–67`; AT9d).
- **Inverted pattern metric:** `distinct_from_random` is true when the affect shift **matches** the discriminant shift (identical inputs → `True`; AT9c). No natural contrast enters the metric.
- **Word-level identity:** last-token identity is computed on whitespace words, not tokenizer IDs.
- **No computable decision table:** it maps caller-supplied strings with no thresholds or equivalence bounds.

**Acceptance tests:**
- **AT9a–d:** a placeholder hash is refused; an altered and resealed lock is refused against a pinned constant; identical affect and discriminant shifts are not "distinct"; the worker refuses to run without the lock.
- **Additional:**
  - The correspondence metric is computed between the intervention shift and the natural-contrast vector.
  - Identity uses tokenizer IDs.
  - Decision outcomes are derived from statistics using thresholds stored in the lock.

## Verified as correct

These parts are correct within their scope:
- **`realized_bf16_perturbation`** is correct as a primitive (torch bf16 path).
- **Residualizer** is fit on training folds only.
- **CI-based superiority flags** are correct (AC1.1).
- **Token policy** is locked.
- **T012 label corrections and the qualitative-findings archive** are recorded (F6, F7(iii)).
- **`archive_monitor_failure`** was added to the **T012** monitor.
- **Primary neutral activations exist** in T011 (`n_primary = 840`, including 120 neutral), so the two vs-neutral contrasts are computable once B8 is fixed.

## Evidence files (all reproducible at $0)

| File | Content |
| --- | --- |
| `test_ipr03_r2_readiness.py` | 26 executable acceptance tests. Place in `tests/` and run with `PYTHONPATH=src:. pytest -q tests/test_ipr03_r2_readiness.py`. At `4045879`: **26 failed, 0 passed**, each for the intended reason. |
| `audit_tests.py` + `audit_tests_output.json` | Self-rejections, exports, integrity, authorization, GPU branch and F-N2 observations |
| `lexical_check.py` + `lexical_check_output.json` | Lexical-control collinearity on tie-free texts |
| `bench_perm.py` + `bench_output.json` | Single-thread runtime measurements |

## Minimum path to readiness

1. **CPU worker (B3–B6, B8):**
   - Fix the self-rejections and bind inputs to manifests.
   - Add the primaries, discriminant families and relaxation-vs-calmness.
   - Rebuild the lexical controls.
   - Cache the residualizer and parallelize.
   - Commit a full-size target-hardware benchmark.
2. **GPU worker (B1, B2):** implement Path-C forward passes with hooks, using the validated image and checkpoint verification, sized to fit the timeout.
3. **Authorization and lifecycle (B7):**
   - Make the launcher and worker checks one predicate.
   - Forward authorization via a Modal Secret or the function env.
   - Apply the spec kwargs.
   - Reuse the IER-01 lifecycle (ledger reservation, monitor, `stop_and_verify`, billing, retrieval).
4. **F-N2 (B9):** regenerate the lock from the real ensemble, pin its hash in code, make enforcement mandatory, and implement the natural-correspondence metric and the computable decision table.
5. **Gate condition:** do not authorize paid execution until `test_ipr03_r2_readiness.py` passes in CI at the launch commit.
