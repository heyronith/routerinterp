# routerinterp

Research repository for investigating whether high-level affective representations causally modulate earlier-layer expert routing across recurrent iterations in looped Mixture-of-Experts (MoE) transformers, and whether altered expert computation modifies the subsequent trajectory of those representations.

Primary candidates: desperation and relaxation. Calmness is the same-quadrant discriminant.

Scientific methodology is documented in `RESEARCH_PROTOCOL.md`. Causal estimands: `docs/CAUSAL_ESTIMAND_SPEC.md`. Dataset plan: `data/DATASET_SPEC.md`. Model strategy: `docs/MODEL_SPEC.md` (Huginn-500B). Compute feasibility: `docs/COMPUTE_FEASIBILITY.md`. Related work: `literature/RELATED_WORK.md`. Task sequencing and IPR gates: `ROADMAP.md`. Phase 1 is complete; IPR-01 is **CLEARED**. T005–T008 are complete; IPR-02 is **CLEARED** under the T009-A research-lead disposition. T009-B-R1 remediated the supplementary scientific scenarios, annotation workflow, and NRC VAD v2.1 methodology. The T009 construct-selection amendment sets relaxation as the second primary representation. T010-A implemented discovery-only representation extraction infrastructure, T010-A-R1 prepared pretrained extraction readiness, T010-A-R2 implemented the executable Modal runner, and T010-A-R3 hardened production lifecycle safety at `$0`. T010 activated the `$1` smoke authorization and attempted the six-narrative pretrained extraction. The detached app was created and terminated cleanly, but function submission failed before extraction. T010-R1 corrected the detached launch context at `$0` additional expenditure and did not retry the smoke job. T010-R2 attempted one additional six-narrative smoke execution under a revised `$2` cumulative ceiling, preserving the prior ledger consume. That launch failed before detached app creation. T010-R3 corrected lexicon staging, attempt isolation, and non-compute preflight order. T010-R4 attempted one pretrained smoke execution under a `$3` cumulative planning budget. Fixture retrieval succeeded, the L40S job started, and extraction failed at checkpoint provenance before the six narratives were captured. T010-R5 binds verified checkpoint identity into extraction metadata. T010-R6 attempted one pretrained smoke execution of that corrected pipeline under a `$4` cumulative planning budget. The L40S job reached extraction after checkpoint provenance verification and failed before the six narratives were captured. T010-R7 corrected remote packaging and passed CPU integration on the GPU image layout. T010-R8 reused that R7 pipeline and extracted six pretrained discovery narratives, producing 48 activation vectors of dimension 1,536. The T009-B assignment set is retained only as an engineering fixture. Test text remains sealed. No paid annotation is authorized. AI ratings are not human validation. The full extraction run remains disabled.

## Roles

See `AGENTS.md`. Summary:

- ChatGPT is the research lead and independent auditor.
- The user controls research decisions and expenditure.
- Cursor implements only the currently authorized task.
- An external research agent conducts read-only independent reviews after each phase (IPR-01–IPR-06).
- Modal definitions exist locally (T003); do not run or deploy them until a later authorized task.
- GitHub is the authoritative project record.

## Local installation

Requires Python 3.11 or newer. If `python3` is older than 3.11, pass an explicit interpreter (for example `python3.12`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` if you later need local secrets. Never commit `.env`.

## Validation

```bash
ruff check .
pytest
```

GitHub Actions runs the same CPU-only lint and test steps on push and pull request. CI installs the pinned Modal SDK for import tests and does not use Modal credentials.

Optional Modal extra (still no remote jobs):

```bash
pip install -e ".[modal]"
python -m routerinterp.execution.dry_run
python -m routerinterp.execution.t005_dry_run   # T005-B cost plan; still no remote contact
python -m routerinterp.execution.t005b_ops plan # Exact T005-B invocations; no remote contact
python -m routerinterp.execution.t005b_ops construct-local  # Real Modal SDK local construction
```

Optional planning helpers (still no torch/xllm/FA3; those stay in the Modal image):

```bash
pip install -e ".[huginn-planning]"
```

## Layout

| Path | Purpose |
| --- | --- |
| `src/routerinterp/` | Installable package (models, instrumentation, representations, interventions, analysis) |
| `configs/` | Compute policy, empty production run approvals, dataset sampling config |
| `data/` | Dataset specification; raw datasets gitignored |
| `experiments/` | Experiment entry points (later tasks) |
| `tests/` | Unit and smoke tests |
| `modal_jobs/` | Modal app definitions (CPU smoke + Huginn prep; not executed in T005-A) |
| `src/routerinterp/models/` | Huginn pins, manifest integrity, native adapter (no weight download) |
| `src/routerinterp/execution/` | Budget preflight, dry-run, and run provenance |
| `configs/xllm_dependencies.toml` | Pinned xLLM/PyTorch/FA3 env specification (image not built) |
| `results/` | Run artifacts (not committed) |
| `figures/` | Generated figures (not committed) |
| `literature/` | Notes on related work |
| `research_log/` | Dated research notes |
| `docs/` | Causal estimands, model spec, compute feasibility |
| `reviews/` | External phase-review brief, template, and IPR reports |
| `tasks/` | Authorized task specifications |
| `paper/` | Manuscript materials |

## Status

- **T001** — Repository initialization: approved (commit `eb7718b55dcd09b7477a51f6c69ce44c5ffd81f2`).
- **T002** — Research protocol and roadmap: approved (commit `44b9183aae7aa99c7f173ff0951468133e5e4288`).
- **T002-A** — Independent phase review governance: approved (commit `12eeeed134fd3b6981ff33441d693acc3e198450`).
- **T003** — Modal infrastructure configuration: not approved (`58e0f41235cd6574738667c61572e69560f5514d`).
- **T003-R1** — Budget and provenance remediation: audited (`47c4a8016ad4689ab172dee7c739891771aa0b8c`).
- **T003-R2** — Targeted correctness fixes: audited (`aa7f7480d83fbbff2b4f4bfdc22d3022dde2385d`).
- **T003-R3** — Final provenance correction: approved with T003 family (`55a89983054b2dd4c9c020cf8fccd8134639ead3`).
- **T004** — Dataset specification: approved (foundation audit `9395445daed6a7f2cad2db6e267cceaac202e9df`); construct amendments in IPR-01-R2.
- **IPR-01** — **CLEARED** (final PASS at `308b13fd0039367561d3b571fc5e0687851dec4c`; original FAIL preserved in `reviews/IPR-01.md` Section A).
- **IPR-01-R1** — F1–F4: approved (`65128471ce3db000c62d80b0a96c0c4ac807c3fd`).
- **IPR-01-R2** — F5/F7/F8/F9-representation: approved (`09104ba71628929a172ef29cd52d6ecb5dfb82b9`).
- **IPR-01-R3** — F6/F9-architecture/F11/F12: approved (`308b13fd0039367561d3b571fc5e0687851dec4c`).
- **Phase 1** — Complete. Non-blocking F-N2/F-N3/F-N6 remain with deadlines before T013/T016/T010.
- **T005-A** — MoE-Huginn integration preparation: audited at `598d4c7…`, not approved.
- **T005-A-R1** — Executable jobs / Xet / lifecycle: audited at `45d24e8…`, partially accepted.
- **T005-A-R2** — Execution correctness: audited at `d34c651…`, remediations required.
- **T005-A-R3** — Final SDK execution corrections: approved at `9c953f8…`.
- **T005-B / R1 / R2** — Authorized remote integration ($15): checkpoint preserved; image-build attempts failed (wheel → clang/FA3 → Modal preflight parse); smoke not started.
- **T005-B-R3** — Remote image-build terminated after runtime ceiling (>7200 s) during FA3 compile; no image ID; smoke not started.
- **T005-B-R4** — $0 recovery investigation: reject unaudited FA3 wheels; prefer bounded `run_function` compile (`tasks/T005-B-R4.md`).
- **T005–T008** — Complete; IPR-02 **CLEARED**.
- **T009–T012** — Executed through T012 scientific closeout (**QUALIFIED_COMPLETE**). Evidence under `execution_records/t009*`–`t012/`.
- **T011-R1** — Corrected priority contrasts executed; nine additional contrasts remain for IPR-03-R1 production CPU (prep implemented; paid auth off).
- **T012** — Technical router visibility PASS; adjusted association **not evaluated** (calibration timeout); discriminant metric **not evaluated** (uninformative); no further T012 compute.
- **IPR-03** — External review archived (`reviews/IPR-03.md`); verdict **APPROVE WITH CONDITIONS**; gate **NOT CLEARED**.
- **IPR-03-R1** — Integrated pre-causal remediation prep (`$0`); F-N2 lock + executable CPU/GPU prep; stop before paid execution. Evidence `execution_records/ipr_03_r1/`.
- **IPR-03-R2** — Complete production implementation (`$0`); genuine Modal CPU/GPU workers; nine-contrast + residualized steering + P2-F1/F2 BF16 paths; stop before benchmarking/paid execution. Evidence `execution_records/ipr_03_r2/`.
- **IPR-03-R3** — Principal Scientist production contract (`$0`); B1–B9 resolved in executable paths; 15-contrast CPU union; dual F-N2 locks; corrected acceptance suite; stop for production-readiness audit. Evidence `execution_records/ipr_03_r3/`.
- **IPR-03 pre-launch** — Canonical directions accepted; F3 control and inference pipeline implemented; remaining paid stages prepared and unauthorized. Evidence `execution_records/ipr_03_prelaunch/`. Gate **NOT CLEARED**.
- **IPR-03 integration** — Remaining campaign connected to production launchers; worker-compatible workloads; corrected T013 inference path wired without execution. Evidence `execution_records/ipr_03_integration/`. Paid execution unauthorized. Gate **NOT CLEARED**.
- **IPR-03 contract closure** — Production launcher, lifecycle settlement, integrated routing contrasts, final engineering gates and interruption recovery are connected. Evidence `execution_records/ipr_03_integration/`. Paid execution unauthorized. Gate **NOT CLEARED**.
- **T013–T016** — Exploratory recovery campaign complete. 24 prompts, 12 topics, 3696 forwards. Cumulative settled spend `$4.71774525`. Paid execution disabled. Sealed test locked.
- **T017** — Scientific synthesis executed pending research-lead audit. Recommendation: conclude the previous pathway with qualified negative findings. Confirmatory protocol not activated. IPR-04 not started.
- **R001** — Scientific foundation for the reformulated Functional State–Routing Feedback campaign. `$0.00`. New records under `docs/reformulation/`. Previous evidence preserved. Paid execution unauthorized. Stop for research-lead audit. IPR-04–IPR-06 pending.
- **R002** — Counterfactual dataset and construct identifiability. `$0.00`. Dataset, audit, revised gates and T017-R1 documentary corrections recorded. Original T017 results and IPR-04 FAIL preserved. No model forwards. Paid execution unauthorized. Stop for research-lead audit. IPR-04 **NOT CLEARED**. The R002 dataset was later rejected.
- **R002-R1** — Scientific dataset correction. `$0.00`. Rejected R002 artifacts preserved. Corrected 240-item dataset, computed identifiability and held-out appraisal-by-action crosses recorded. No model forwards. Stop for research-lead audit.
- **R003** — Final construct identification and pilot protocol lock. `$0.00`. Constraint labels treated as constraint evaluation. Dataset later rejected and preserved. IPR-R1 **REMEDIATE**. No model forwards.
- **R003-R1** — Independent A/D/C redesign after IPR-R1. `$0.00`. Dataset preserved. Later recorded as **design-stage non-identifiability**. No model forwards.
- **FINAL** — Research campaign closure. `$0.00`. Terminal **STOP**. Subsequent research tasks disabled. Qualified negative-results report: `docs/TERMINAL_QUALIFIED_NEGATIVE_RESULTS.md`. Affect representations and routing feedback are not claimed absent. Publication not authorized. Stop for final audit.

See `ROADMAP.md` for the full task list and `reviews/` for gate procedure.
