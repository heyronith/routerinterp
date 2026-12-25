# Roadmap

**Status:** Phase 1 **complete**. IPR-01 **CLEARED**. **T005–T008 complete**. **IPR-02 CLEARED**. **T009–T012** executed; T012 scientific closeout **QUALIFIED_COMPLETE** (labels corrected under IPR-03-F6: association **not evaluated**; discriminant metric **not evaluated**). **IPR-03** external review archived at `afc8170…` — **APPROVE WITH CONDITIONS**; gate **NOT CLEARED**. **IPR-03-R1** prep complete. **IPR-03-R2** / **IPR-03-R3** historical implementations retained but **superseded** for production-readiness claims (see `execution_records/ipr_03_r4/SUPERSESSION_NOTICE.md`). **IPR-03-R4** authorized production implementation (`$0`) — B1–B9 addressed via T008/T010/T011 reuse; Path-C GPU adapter; parallel CPU; dual locks; genuine lifecycle; original-strength acceptance suite; benchmark entrypoints (not executed); evidence `execution_records/ipr_03_r4/`; stop for principal-scientist audit (paid auth off). **IPR-03 pre-launch** records canonical direction acceptance and implements the remaining F3/F4 preparation (`execution_records/ipr_03_prelaunch/`). **IPR-03 integration** connects the remaining campaign to production launchers (`execution_records/ipr_03_integration/`). **IPR-03 contract closure** binds lifecycle settlement, integrated routing contrasts, final engineering gates and interruption recovery to those production paths. **IPR-03 prospective** FAIL numerical at `9e8b4d8…` and **IPR-03 relative-dose** FAIL integrity at `856c121…` remain permanent. **IPR-03-A** hypothesis-first amendment independently reviewed at `a6b5c24…` (**FAIL — REMEDIATION REQUIRED**, archived `reviews/IPR-03-A.md`). **T013–T016** exploratory execution failed at `79910f6…`; recovery invocation 0000 completed at `2214704…`; continuation completed recovery invocations 0001–0005 at `fc0db53…` under a `$5.50` ceiling; paid execution disabled. **T017** synthesized the archived 24-prompt campaign at baseline `e5e75f6…` with `$0` additional expenditure; confirmatory protocol not activated; sealed test locked; stop for research-lead audit; IPR-03 gate **NOT CLEARED**. **R001** reformulation foundation executed at baseline `757192b…` under a new campaign record; `$0.00`; previous findings preserved; paid execution unauthorized; stop for research-lead audit. **R002** counterfactual dataset and construct identifiability executed at baseline `6e550f5…`; `$0.00`; IPR-04 report archived; T017-R1 documentary corrections recorded; original FAIL preserved; no forwards; paid execution unauthorized; stop for research-lead audit. **R002-R1** scientific dataset correction executed at baseline `24bc406…`; `$0.00`; rejected R002 dataset preserved; corrected dataset and computed identifiability recorded; no forwards; stop for research-lead audit. **R003** construct lock executed at `$0.00`; IPR-R1 **REMEDIATE**; dataset later rejected and preserved. **R003-R1** A/D/C redesign executed at baseline `f5a47b5…` and archived at `24bb94d…`; later recorded as **design-stage non-identifiability**. **FINAL** campaign closure at baseline `24bb94d…`; `$0.00`; terminal **STOP**; subsequent research tasks disabled; qualified negative-results report in `docs/TERMINAL_QUALIFIED_NEGATIVE_RESULTS.md`; publication not authorized.


**Budget (T005-P-R1 / T005-M):** project target **$100** (≤$30 credits; overrun needs explicit user approval, not auto-abandon); personal max **$70**; conservative planning **$55** (historical platform ≈**$5.06** + phase ceilings). Ledger auth ≈**$13.05** ≠ platform billed. Fail-closed authorizations preserved. Huginn-500B only; replication deferred. H1 confirmatory (power-gated); H2 confirmatory gated on H1; H3 pre-registered exploratory.

**Source:** Research-lead specifications through IPR-01 clearance, T005-P, and T005-P-R1. Do not independently add, reorder, or expand implementation tasks T001–T026 beyond research-lead amendments. Independent phase review gates (IPR-01–IPR-06) are mandatory governance, not additional scientific tasks.

Paid compute is not authorized until a later task and explicit user approval. No paid annotation is authorized. No subsequent phase begins until its preceding IPR gate is cleared. Model strategy: Huginn-500B (`docs/MODEL_SPEC.md`); runtime: `docs/MINIMAL_PYTORCH_RUNTIME.md`; lifetime budget: `configs/lifetime_budget.toml`.

## Independent phase review gates

| Gate | After | Focus | Status |
| --- | --- | --- | --- |
| IPR-01 | T004 | Novelty, methodology, dataset design, and feasibility | **CLEARED** (final re-review `reviews/IPR-01-FINAL.md`; original FAIL preserved in `reviews/IPR-01.md` Section A) |
| IPR-02 | T008 | Architecture mapping, instrumentation, and measurement correctness | **CLEARED** (verbatim review `reviews/IPR-02.md`; response `reviews/IPR-02-RESPONSE.md`) |
| IPR-03 | T012 | Representation validity and confounding variables | **APPROVE WITH CONDITIONS** (review at `afc8170…`); gate **NOT CLEARED** pending C1–C4 verification after IPR-03-R1 |
| IPR-04 | T017 | Causal evidence, statistical validity, and scaling justification | **FAIL — REMEDIATION REQUIRED** archived at `reviews/IPR-04.md`; T017-R1 documentary corrections recorded; gate **NOT CLEARED** pending research-lead evaluation and independent verification |
| IPR-05 | T022 | Replication, robustness, and alternative explanations | Disabled by terminal STOP |
| IPR-06 | T026 | Manuscript claims and reproducibility | Disabled by terminal STOP; publication not authorized |

No publication release occurs until IPR-06 is cleared.

### Non-blocking IPR-01 recommendations (deadlines)

| ID | Requirement | Deadline |
| --- | --- | --- |
| F-N2 | Distinguish routing **magnitude** superiority (vs random + semantic + lexical) from **discriminant-pattern** specificity; match natural contrasts to intervention window/iteration/token policy | **Locked** in IPR-03-R1 (`execution_records/ipr_03_r1/fn2_lock.json`); enforce before **T013** |
| F-N3 | Specify replay fidelity metrics; state H3 readout orientation and +k = amplification | Before **T016** and the **T017** lock |
| F-N6 | Word-level NRC VAD v2.1 matching, coverage, and discovery-only residualization finalized in `docs/T009_VAD_WORD_LEVEL.md`; Ye et al. / H200 attributions unchanged. T010 still unauthorized. | Before **T010** |

F-N1, F-N4, and F-N5 are resolved in the clearance record.

## Phase 1 — Foundation (complete)

| ID | Task | Status |
| --- | --- | --- |
| T001 | Repository initialization | Approved (`eb7718b55dcd09b7477a51f6c69ce44c5ffd81f2`) |
| T002 | Research protocol | Approved (`44b9183aae7aa99c7f173ff0951468133e5e4288`) |
| T002-A | Independent phase review governance | Approved (`12eeeed134fd3b6981ff33441d693acc3e198450`) |
| T003 | Modal configuration | Not approved (`58e0f41235cd6574738667c61572e69560f5514d`); see T003-R1 |
| T003-R1 | Budget and provenance remediation | Audited (`47c4a8016ad4689ab172dee7c739891771aa0b8c`) |
| T003-R2 | Targeted correctness fixes | Audited (`aa7f7480d83fbbff2b4f4bfdc22d3022dde2385d`) |
| T003-R3 | Final provenance correction | Approved with T003 family (`55a89983054b2dd4c9c020cf8fccd8134639ead3`) |
| T004 | Dataset specification | Approved (`9395445daed6a7f2cad2db6e267cceaac202e9df`); R2 amendments |
| IPR-01 | Phase 1 external review | **CLEARED** (FAIL at `9395445` preserved; final PASS at `308b13f`) |
| IPR-01-R1 | F1–F4 methodology remediation | Approved (`65128471ce3db000c62d80b0a96c0c4ac807c3fd`) |
| IPR-01-R2 | F5/F7/F8/F9-representation remediation | Approved (`09104ba71628929a172ef29cd52d6ecb5dfb82b9`) |
| IPR-01-R3 | F6/F9-architecture/F11/F12 model–compute–records | Approved (`308b13fd0039367561d3b571fc5e0687851dec4c`) |

## Phase 2 — Instrumentation

May proceed after IPR-01 clearance. T005-A is the authorized local preparation; T005-B requires separate user spend approval.

| ID | Task | Status |
| --- | --- | --- |
| T005-A | Huginn integration preparation | Audited `598d4c7…` — **not approved** |
| T005-A-R1 | Executable jobs / Xet / guarded lifecycle | Audited `45d24e8…` — **partially accepted** |
| T005-A-R2 | Lifecycle, resource, FA3, provenance correctness | Audited `d34c651…` — remediations required |
| T005-A-R3 | Final SDK execution corrections | **Approved** at `9c953f8…` |
| T005-B | Authorized volume/download/image/smoke (campaign ceiling **$18**) | Checkpoint OK; image-build failed |
| T005-B-R1 | Controlled image rebuild (`T005-B-image-build-R1`) | Failed — FA3 clang++/wheel-URL |
| T005-B-R2 | gcc-13 CUDA compiler correction (`T005-B-image-build-R2`) | **Stopped** — Modal multiline run_commands parse; smoke not started |
| T005-B-R3 | Staged pipeline + remote image-build-R3 | **Terminated** — runtime ceiling exceeded; no image ID |
| T005-B-R4 | Recovery investigation + bounded compile prep + remote R4 | R4 remote **failed** (client disconnect); evidence `177dd0b…` |
| T005-P | Minimal PyTorch runtime specification (discontinue FA3 compile path) | Spec at `3e3b868…` |
| T005-P-R1 | Budget-constrained redesign (112 schedule, cache/batch gates, L40S, power, $100 lifetime) | Spec at baseline for T005-M |
| T005-M | Minimal Huginn runtime + audit corrections ($0 local) | Audited; remediations in T005-M-R1 |
| T005-M-R1 | Runtime audit remediation (Ruff, CI deps, routing/cache/loader) | Audited; remediations in T005-M-R2 |
| T005-M-R2 | Native artifact compatibility (nested config/index/manifest) | Audited; remediations in T005-M-R3 |
| T005-M-R3 | Final loader placement + workspace RO preflight / smoke plan | Audited baseline for T005-S0 (`317bf45…`) |
| T005-S0 | Pretrained execution preparation (PyTorch Modal pipeline, proposed ≤$5 auths, L40S smoke prep) | Prepare-only at `4b11c33…` |
| T005-S0-R1 | Connect guarded execution path (watchdog, workspace, ledger, pinned image; still not launched) | Guard wiring at `1b6c05e…` |
| T005-S0-R2 | Final launch readiness (checkpoint records, provenance, deps, failure evidence, sequential cmds) | Audited baseline for T005-S0-R3 (`5e9b712…`) |
| T005-S0-R3 | Dependency compatibility (NumPy 2.4.5, torch 2.6.0+cu124, genuine resolve, credential/record gates) | Audited baseline for T005-S1 (`78dd059…`) |
| T005-S1 | Authorized pretrained execution ($5; image/volume/checkpoint/L40S smoke) | Audited baseline for T005-S2-A (`2e20fa8…`) |
| T005-S2-A | Pretrained fidelity preparation (protocols, thresholds, L40S plan; $0) | Audited baseline for T005-S2-B (`c858528…`) |
| T005-S2-B | Executable fidelity validation (evaluators, locked targets, calib ≤$2 prep; $0) | Audited baseline for T005-S2-B-R1 (`8b4be1b…`) |
| T005-S2-B-R1 | Calibration execution readiness (external model throughput, Modal entrypoint, proposed ≤$2; $0) | Audited → S2-B-R2 / S2-C |
| T005-S2-C | Pretrained throughput calibration (L40S; ≤$2) | Audited baseline for S2-D |
| T005-S2-D / R1 | Behavioral pilot prepare + integration ($0) | Audited → S2-E |
| T005-S2-E | Behavioral fidelity pilot execution (HS/ARC N=100; ≤$2) | Audited baseline for S2-F (`e244833…`) |
| T005-S2-F / F-R1 | Independent pretrained numerical fidelity prepare + integration | Audited → S2-G |
| T005-S2-G | Pretrained numerical fidelity execution (L40S; ≤$2) | **Complete** — gates ok; evidence `execution_records/t005s2g/` |
| T005-S2-H / H-R1 | Full behavioral validation prepare + execution integration | Audited → S2-I |
| T005-S2-I | Full behavioral fidelity execution (HS 10,042 + ARC 2,376 paired; ≤$8+$5) | **Complete** — B1/B2 ok; evidence `execution_records/t005s2i/` (`3121b69…`) |
| T005-S2-J | Final evidence archival (CPU; volume retrieve; McNemar/CI; Appendix C ambiguity) | **Complete** — evidence `execution_records/t005s2j/` |
| ITR-01 | Independent technical review of Huginn runtime / fidelity | Original **FAIL** at `f561e4b…` preserved (`reviews/ITR-01.md`); **CLEARED** — **PASS WITH NON-BLOCKING RECOMMENDATIONS** (`reviews/ITR-01-RESPONSE-T006.md`) |
| ITR-01-R1 | Source fidelity remediation + validation preparation ($0) | **Prepare complete** — F1 fixed; F2–F5 prepared; evidence `execution_records/itr01_r1/` |
| ITR-01-R1-A | Differential study execution readiness ($0) | **Prepare complete** — path D / FLASH / harness / floor / carryover / cost / Modal; evidence `execution_records/itr01_r1a/`; **no GPU yet** |
| ITR-01-R1-B | Final differential execution integration ($0) | **Prepare complete** — executable Modal body, Modal FA2 feasibility, floor/activation gates, CI tokenizer, CPU orchestration; evidence `execution_records/itr01_r1b/`; **auth proposed** |
| ITR-01-R2 / R2-A | Paid differential + offline evidence analysis | **Complete** — C-vs-D exact-zero vs fallback; stock FA2 = failed dependency probe; evidence `execution_records/itr01_r2/` + `itr01_r2_a/` |
| ITR-01-R3 | Final numerical policy + Path-C behavioral validation (≤$3) | **Policy locked; behavioral incomplete** — ≤$3 headroom exhausted on aborted launches; evidence `execution_records/itr01_r3/` |
| ITR-01-R3-A | Behavioral completion (additional ≤$3; CPU preflight → Path-C B=1) | **Complete; scientific FAIL** — coverage 500/500; HS/ARC agreement <99%; archived `execution_records/itr01_r3a/`; no retry |
| ITR-01-R4 | Full Path-C behavioral revalidation (≤$10; full HS + ARC paired) | **Complete; scientific PASS** — HS 55.48% / ARC Δ −9.30 pp; archived `execution_records/itr01_r4/` |
| T005 | Huginn-500B integration (complete only after runtime + fidelity gate) | **Complete** — Path-C locked; R4 behavioral PASS; ITR-01 cleared |
| T006 | Architecture mapping (empirical 8/12/8 map; cross-iteration routers; site verification; F8; Path-C prefix-cache) | **Complete** — Path-C map/F8/cache exact; prefix-cache adopted; ≤$3; evidence `execution_records/t006/` |

### ITR-01 non-blocking remediation deadlines (F6–F11)

| ID | Requirement | Deadline |
| --- | --- | --- |
| ITR-01-F6 | GPU batch invariance of batched intervention path (B=1 vs B∈{2,8,32} flip floor); **severity escalated to Major** (ITR-01-R3) | Before **any batched T008 data** / with T008 flip-floor |
| Pooled statistical criterion | Preregister replacement for prospectively retired per-site 2× floor | **T008-A** preregistered (`T008-instrumentation-validation-prereg-v1`) |
| N2 | Isolated pretrained RMSNorm correction effect not quantified (record only) | Recorded in `execution_records/itr01_r3/outstanding_findings.json` |
| ITR-01-F7 | Intervention API: per-(iteration, layer) identity replay + weight clamping | **T008** |
| ITR-01-F8 | Characterize reinjection decay (`exp(−dt·a)`, retained vs injected norms) | **T006** complete; full `D` archived; equation verify in T007 hooks |
| ITR-01-F9 | Align CI torch to production CPU pin; mark network tests skippable offline | **T006** housekeeping |
| ITR-01-F10 | Bind HellaSwag identity to (`index`, `ind`, `source_id`) | **T006** closeout (`hellaswag_identity`) |
| Stock-kernel equivalence | Exact stock xLLM CUDA kernel equivalence | **Not blocking** — remains undocumented as established; bounded fidelity claim applies |
| ITR-01-F11 | Budget accounting note (monthly credits) | Planning only — no code deadline |
| T007 | Instrumentation (hooks; injection records; clamp/replay; `tokens_per_expert`) | **Implemented**; **T007-R1** + **T007-R2** (`$0`) — live module Path-C enforcement, downstream positive control, T008 acceptance criteria; reports `docs/T007_R1_CORRECTION_REPORT.md`, `docs/T007_R2_CORRECTION_REPORT.md` |
| T008-A | Instrumentation validation preparation (preflight, campaign, prereg, Modal readiness; $0) | **Prepare complete** — evidence `execution_records/t008_a/` (preserved) |
| T008-A-R1 | Execution readiness corrections (32-prompt catalog, pooled math, detached Modal, stop-on-fail; $0) | **Prepare complete** — evidence `execution_records/t008_a_r1/` (preserved); **no GPU yet** |
| T008-A-R2 | Final launch readiness (5 stability repeats, observed floor, catalog SHA pin, termination/watchdog, suite N; $0) | **Prepare complete** — evidence `execution_records/t008_a_r2/`; **no GPU yet** |
| T008-B | Pretrained instrumentation validation execution (32 prompts; Path-C L40S; $8 ceiling) | **Complete** — evidence `execution_records/t008_b/` |
| T008 | Instrumentation validation (hooked=unhooked; identity; engineering positive control; throughput; expanded prefix-cache) | **Complete** |
| IPR-02 | Phase 2 external review | **CLEARED** — PASS WITH NON-BLOCKING RECOMMENDATIONS; P2-F1/F2 gates before scientific interventions |

## Phase 3 — Representations

IPR-02 cleared. T009 construct-selection amendment and T010 readiness are executed at `$0`. T010-A implemented extraction infrastructure, T010-A-R1 prepared pretrained extraction, T010-A-R2 implemented the executable Modal runner, and T010-A-R3 hardened production lifecycle safety at `$0`. T010 attempted the authorized smoke extraction and failed before the six narratives were extracted. T010-R1 corrected the detached launch context without retrying the smoke job. T010-R2 attempted one additional smoke execution under the revised `$2` cumulative ceiling; the launch failed before detached app creation. T010-R3 corrected execution readiness without authorizing additional paid execution. T010-R4 attempted one pretrained smoke execution under a `$3` cumulative planning budget; the job failed at checkpoint provenance before the six narratives were extracted. T010-R5 corrected checkpoint-provenance propagation without authorizing additional paid execution. T010-R6 attempted one pretrained smoke execution of the corrected pipeline under a `$4` cumulative planning budget; the job failed before the six narratives were extracted. T010-R7 corrected remote config packaging, passed CPU integration on the GPU image layout, and refused GPU smoke launch because no current GPU grant can cover the remaining `$4` headroom. T010-R8 reused the R7 pipeline and extracted six pretrained discovery narratives. Full extraction remains disabled.

| ID | Task | Status |
| --- | --- | --- |
| T009-A | Dataset preparation and IPR-02 clearance record (`$0`) | **Executed** — evidence `execution_records/t009_a/` |
| T009-A-R1 | Dataset preparation remediation (`$0`) | **Accepted with conditions** — evidence `execution_records/t009_a_r1/` |
| T009-B | Dataset finalization (`$0`) | **Executed** — evidence `execution_records/t009_b/` |
| T009-B-R1 | Scientific dataset remediation (`$0`) | **Executed** — evidence `execution_records/t009_b_r1/` |
| T009 construct amendment | Replace calmness with relaxation as second primary; T010 readiness (`$0`) | **Executed** — evidence `execution_records/t009_construct_amendment/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T009 | Dataset preparation | **Construct amendment executed**; audit pending |
| T010-A | Representation extraction implementation (`$0`; pretrained run unauthorized) | **Executed** — evidence `execution_records/t010_a/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-A-R1 | Pretrained extraction readiness (`$0`; GPU run unauthorized) | **Executed** — evidence `execution_records/t010_a_r1/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-A-R2 | Executable Modal runner (`$0`; GPU run unauthorized) | **Executed** — evidence `execution_records/t010_a_r2/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-A-R3 | Production lifecycle safety (`$0`; GPU run unauthorized) | **Executed** — evidence `execution_records/t010_a_r3/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010 | Representation extraction smoke test (`$1` authorized; full run disabled) | **Attempted** — app created and terminated; spawn failed before extraction; evidence `execution_records/t010/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-R1 | Targeted launch correction (`$0` additional; no retry) | **Executed** — evidence `execution_records/t010_r1/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-R2 | Pretrained smoke execution (revised `$2` cumulative ceiling; one additional smoke run) | **Attempted** — launch failed before detached app creation; evidence `execution_records/t010_r2/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-R3 | Execution readiness correction (no additional paid execution) | **Executed** — evidence `execution_records/t010_r3/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-R4 | Pretrained smoke execution (`$3` cumulative planning budget; one smoke run) | **Attempted** — provenance failure before extraction; evidence `execution_records/t010_r4/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-R5 | Checkpoint provenance correction (no additional paid execution) | **Executed** — evidence `execution_records/t010_r5/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-R6 | Pretrained smoke execution (`$4` cumulative planning budget; one smoke run) | **Attempted** — extraction failed before narrative capture; evidence `execution_records/t010_r6/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-R7 | Remote integration validation and smoke execution | **Executed** — CPU integration passed; GPU smoke not launched; evidence `execution_records/t010_r7/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T010-R8 | Pretrained smoke execution (`$5` cumulative planning budget; one smoke run) | **Executed** — 48 vectors of dimension 1536 extracted; evidence `execution_records/t010_r8/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T011 | Representation validation (end-of-core decodability; lexical, stylistic, topic, VAD, discriminant controls) | **Executed** — evidence `execution_records/t011/`; research-lead disposition recorded (IPR-03-R1 F9); inspected at IPR-03 |
| T011-R1 | Corrected nested discovery analysis (Modal CPU; `$30` cumulative) | **Executed** — 24/24 iterations, 4800/4800 perms; evidence `execution_records/t011_r1/`; stop for independent audit |
| T011-R2 | Session reproducibility and scientific feasibility plan (`$0`) | **Executed (planning only)** — paired re-extraction design, frozen acceptance criteria, residualization audit; evidence `execution_records/t011_r2/` |
| T011-R2-A | Reproducibility protocol finalization (`$0`) | **Executed (protocol only)** — corrected session-probe/precision/grouping/aggregation; evidence `execution_records/t011_r2/protocol/` |
| T011-R2-A-R1 | Final execution readiness (`$0`) | **Executed (readiness only)** — contrasts×iters/masks, tie-aware Spearman, unified gates; evidence `execution_records/t011_r2/readiness/` |
| T011-R2-A-R2 | Comprehensive production readiness audit (`$0`) | **Executed** — Path-C adapter, historical loader, Modal orchestrator; evidence `execution_records/t011_r2/production_readiness/` |
| T011-R2-A-R3 | Integrated execution gate (`$0`; ceiling `$15`) | **Executed; superseded by R4** — evidence `execution_records/t011_r2/execution_gate/` |
| T011-R2-A-R4 | Real experiment execution integration (`$0`; ceiling `$15`) | **Executed** — T010 Modal reuse; genuine-analyze path; evidence `execution_records/t011_r2/execution_integration/` |
| T011-R2-B | Paired Path-C extraction (≤`$15` T011-R2; measured) | **Executed** — app `ap-LsK2EjM5lqXNLPb3Jz3zK1`; SHA `e0dce79…`; measured `$0.238578`; evidence `execution_records/t011_r2/paired_extraction/` |
| T011-R2-C | Blinded statistical / closeout correction (`$0`) | **Executed** — R1-N1 estimand clarification; evidence `execution_records/t011_r2/closeout_correction/` |
| T011-R2-D / D-R1 / D-R2 | CPU analysis prep → executable path → execution-gate amendment (`$0` corrections) | **Executed** — evidence `execution_records/t011_r2/analysis_preparation/`, `cpu_analysis_*` |
| T011-R2-D-R2 run | Authorized Modal CPU analysis (`$2.50` envelope) | **Executed** — unified decision pass; measured `$0.017622` (+ failed attempt `$0.000352`); evidence `execution_records/t011_r2/cpu_analysis_authorized_run/` |
| T011-R2 scientific closeout | Artifact-bound acceptance archive + expenditure + claim boundaries (`$0`) | **PASS** (research-lead) — representation reproducibility only; evidence `execution_records/t011_r2/scientific_closeout/`; affect specificity and causal validity **not** claimed |
| T012-A | Router visibility validation and execution preparation (`$0`) | **Executed (prep only)** — audit (routing extraction necessary; reuse pilot/directions/instrumentation); alignment + F-N2 magnitude vs discriminant; prespecified controls/estimands/negative controls; synthetic verification; Modal resource envelope; evidence `execution_records/t012/`; **stop before paid execution** |
| T012-B | Production router visibility (GPU extract + Modal CPU analyze) | **Executed** — Path-C routing traces (120×24); measured ≈`$0.156`; evidence `execution_records/t012/production/`; association multiplicity path later corrected by T012-C |
| T012-C | Statistical integrity correction (`$0` prep) | **Prep complete; superseded by T012-D** — evidence `execution_records/t012/production/t012_c/`; IER-02 blocked paid CPU |
| T012-D | Comprehensive statistical and execution remediation (`$0` prep) | **Prep complete** — IER-02 F1–F11; frozen `T012-D-STAT-01`; evidence `execution_records/t012/production/t012_d/`; **stop before paid execution** |
| T012-D-R1 | Final integrated execution readiness (`$0`) | **Prep complete** — evidence `t012_d/r1_readiness/` |
| T012-D-R2 | Integrated calibration and analysis closeout | **Executed** — one Modal calibration at `cdd9169…` timed out (7200s) before acceptance; analysis not run; measured `$1.051341`; evidence `t012_d/r2_closeout/`; auth restored off |
| T012 scientific closeout | Artifact-bound research-lead archive + expenditure + claim boundaries (`$0`) | **QUALIFIED_COMPLETE** — technical visibility PASS; association inconclusive; discriminant distinctness failed; calibration incomplete; no causal/affect claims; no further T012 compute; evidence `execution_records/t012/scientific_closeout/` |
| T012 | Router visibility (observational association after correction) | **Qualified complete** (research-lead); see scientific closeout; no further T012 computation authorized |
| IPR-03 | Phase 3 external review | **APPROVE WITH CONDITIONS** at `afc8170…`; **NOT CLEARED** |
| IPR-03-R1 | Integrated pre-causal remediation (`$0` prep) | **Prep complete** — F1–F4/F6–F9 + F8 infra; F5/F7(iv)/F10–F13 registered; evidence `execution_records/ipr_03_r1/`; stop before paid execution |
| IPR-03-R2 | Complete production implementation (`$0`) | **Implementation complete** — genuine Modal workers; nine-contrast + activation-space residualization + P2 BF16 paths; derived cost envelopes; evidence `execution_records/ipr_03_r2/`; stop before benchmarking/paid execution; IPR-03 **NOT CLEARED** |
| IPR-03-R3 | Principal Scientist production contract (`$0`) | **Superseded by R4** — historical evidence retained; readiness claims withdrawn (`execution_records/ipr_03_r4/SUPERSESSION_NOTICE.md`); IPR-03 **NOT CLEARED** |
| IPR-03-R4 | Authorized production implementation (`$0`) | **Implementation complete (prep)** — T008/T010/T011 reuse; Path-C GPU + parallel CPU; dual locks; lifecycle; acceptance `tests/test_ipr03_r4_acceptance.py`; benchmark entrypoints not executed; evidence `execution_records/ipr_03_r4/`; stop for principal-scientist audit; paid auth off; IPR-03 **NOT CLEARED** |
| IPR-03-R4.1 | Production integration corrections (`$0`) | T007-aligned Path-C adapter tested on miniature Huginn; authorized benchmark lifecycle paths; bounded chunks; T011-R2 reservation, watchdogs, billing and retrieval; authenticated production manifests; methodology lock without precomputed ensemble hash; evidence `execution_records/ipr_03_r4_1/`; IPR-03 **NOT CLEARED** |
| IPR-03 prospective | Authorized prospective positive-control evaluation | **FAIL numerical** at `9e8b4d8…`; measured `$0.05078277`; closeout `cc0a880…`; IPR-03 **NOT CLEARED** |
| IPR-03 relative-dose | Relative-dose successor experiment | **FAIL integrity** at `856c121…`; missing 16 calibration carried-state chunks; measured `$0.046992`; independent reviewer approved a conditional recovery; research leadership subsequently suspended it; IPR-03 **NOT CLEARED** |
| IPR-03-A | Hypothesis-first research amendment (`$0` prep) | Independently reviewed at `a6b5c24…`; **FAIL — REMEDIATION REQUIRED**; review archived; IPR-03 **NOT CLEARED** |
| T013–T016 | Scientific campaign continuation (`$5.50` ceiling) | **Complete** — 24 prompts, 12 topics, 3696 forwards; cumulative spend `$4.71774525`; paid execution disabled; closeout `e5e75f6…`; IPR-03 **NOT CLEARED** |
| T017 | Scientific synthesis and research adjudication (`$0`) | **Executed pending audit** — evidence authenticated; H1–H3 synthesized; recommendation: conclude current pathway with qualified negative findings; confirmatory protocol not activated; sealed test locked; evidence `execution_records/t017/`; IPR-03 **NOT CLEARED** |

## Phase 4 — Causal experiments

Exploratory T013–T016 completed all six recovery invocations. T017 synthesized that archived evidence and did not activate a confirmatory protocol. R001–R003-R1 reformulation work was executed at `$0` and is preserved. FINAL recorded R003-R1 as design-stage non-identifiability and issued terminal STOP. T018–T020, R004+, paid execution, sealed-test access and publication remain unauthorized. IPR-03 and IPR-04 remain uncleared.

| ID | Task | Status |
| --- | --- | --- |
| T013 | Activation interventions (F-N2 due before start) | **Complete** — exploratory campaign executed; F-N2 confirmatory PASS not claimed |
| T014 | Cross-loop routing effects | **Complete** — exploratory H1 routing measurements archived |
| T015 | Route freezing | **Complete** — exploratory B/C clamp measurements archived |
| T016 | Route replay (F-N3 due before start) | **Complete** — exploratory D replay measurements archived; mechanical integrity distinguished from scientific replay |
| T017 | Scientific synthesis, go/no-go adjudication (test partition remains sealed; confirmatory protocol not activated) | **Executed pending research-lead audit** — recommendation: conclude current pathway with qualified negative findings |
| IPR-04 | Phase 4 external review of pilot evidence | **FAIL — REMEDIATION REQUIRED**; F1–F4 closure recomputation recorded; **NOT CLEARED** pending final audit |
| R001 | Reformulation scientific foundation and functional construct validation | **Executed** — `$0.00`; `docs/reformulation/`; previous pathway not reinterpreted as success |
| R002–R003-R1 | Reformulation dataset and protocol work | **Executed at `$0` and preserved**; R003-R1 recorded as design-stage non-identifiability |
| FINAL | Research campaign closure | **STOP** — subsequent tasks disabled; `$0.00` |

## Phase 5 — Replication / confirmatory execution

Disabled by terminal STOP. Does not begin.

| ID | Task | Status |
| --- | --- | --- |
| T018 | Pilot replication / robustness on Huginn-500B (seeds, subsets) | **Disabled** |
| T019 | Optional within-architecture robustness (e.g. Huginn 336B) if authorized | **Deferred / disabled** |
| T020 | **Confirmatory** causal experiments on Huginn-500B — **first opening of the sealed test partition** | **Disabled**; sealed test remains locked |
| T021 | Control architectures / MoE-Ouro replication | **Deferred / disabled** |
| T022 | Robustness analysis | **Disabled** |
| IPR-05 | Phase 5 external review | **Disabled** |

## Phase 6 — Publication

Disabled. Publication is not authorized.

| ID | Task | Status |
| --- | --- | --- |
| T023 | Statistical analysis | **Disabled** |
| T024 | Scientific visualization | **Disabled** |
| T025 | Manuscript (include pre-publication rename decision) | **Disabled**; publication not authorized |
| T026 | Reproducibility audit | **Disabled** |
| IPR-06 | Phase 6 external review | **Disabled** |
