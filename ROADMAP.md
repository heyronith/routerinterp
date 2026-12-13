# Roadmap

**Status:** T003 family approved (final commit `55a89983054b2dd4c9c020cf8fccd8134639ead3`). T004 specification approved (foundation audit at `9395445daed6a7f2cad2db6e267cceaac202e9df`). IPR-01-R1 approved (`65128471ce3db000c62d80b0a96c0c4ac807c3fd`). IPR-01-R2 implements F5/F7/F8/F9-representation documentation. IPR-01 gate **NOT CLEARED**. IPR-01-R3 not started.

**Source:** Research-lead specifications for T002, T002-A, IPR-01-R1, and IPR-01-R2. Do not independently add, reorder, or expand implementation tasks T001–T026. Independent phase review gates (IPR-01–IPR-06) are mandatory governance, not additional scientific tasks.

Paid compute is not authorized. No paid annotation is authorized. T005 and later tasks must not begin until independently approved. No subsequent phase begins until its preceding IPR gate is cleared. T003 does not authorize remote Modal execution. T004 / IPR-01-R2 do not authorize dataset download, generation, or annotation execution. IPR-01-R2 does not authorize R3 or T005.

## Independent phase review gates

Reports are stored as `reviews/IPR-01.md` through `reviews/IPR-06.md` only when an external review is conducted. Do not fabricate reports.

| Gate | After | Focus | Status |
| --- | --- | --- | --- |
| IPR-01 | T004 | Novelty, methodology, dataset design, and feasibility | **NOT CLEARED** (FAIL at `9395445`; R1 approved; R2 filed pending audit; F6 open) |
| IPR-02 | T008 | Architecture mapping, instrumentation, and measurement correctness | Pending |
| IPR-03 | T012 | Representation validity and confounding variables | Pending |
| IPR-04 | T017 | Causal evidence, statistical validity, and scaling justification | Pending |
| IPR-05 | T022 | Replication, robustness, and alternative explanations | Pending |
| IPR-06 | T026 | Manuscript claims and reproducibility | Pending |

No publication release occurs until IPR-06 is cleared.

## Phase 1 — Foundation

| ID | Task | Status |
| --- | --- | --- |
| T001 | Repository initialization | Approved (commit `eb7718b55dcd09b7477a51f6c69ce44c5ffd81f2`) |
| T002 | Research protocol | Approved (commit `44b9183aae7aa99c7f173ff0951468133e5e4288`) |
| T002-A | Independent phase review governance | Approved (commit `12eeeed134fd3b6981ff33441d693acc3e198450`) |
| T003 | Modal configuration | Not approved (`58e0f41235cd6574738667c61572e69560f5514d`); see T003-R1 |
| T003-R1 | Budget and provenance remediation | Audited (`47c4a8016ad4689ab172dee7c739891771aa0b8c`); remaining defects in T003-R2 |
| T003-R2 | Targeted correctness fixes | Audited (`aa7f7480d83fbbff2b4f4bfdc22d3022dde2385d`); remaining provenance in T003-R3 |
| T003-R3 | Final provenance correction | Approved with T003 family (`55a89983054b2dd4c9c020cf8fccd8134639ead3`) |
| T004 | Dataset specification | Approved (foundation audit commit `9395445daed6a7f2cad2db6e267cceaac202e9df`); construct amendments in IPR-01-R2 |
| IPR-01 | Phase 1 external review | Filed; **NOT CLEARED** (FAIL at `9395445`) |
| IPR-01-R1 | F1–F4 scientific methodology remediation | Approved (`65128471ce3db000c62d80b0a96c0c4ac807c3fd`) |
| IPR-01-R2 | F5/F7/F8/F9-representation dataset and construct remediation | Implemented (docs only); pending research-lead audit |
| IPR-01-R3 | F6 model strategy / compute remediation | Not started |

## Phase 2 — Instrumentation

Does not begin until IPR-01 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T005 | Pilot model integration | Not started |
| T006 | Architecture mapping | Not started (F1–F4 requirements recorded in `docs/CAUSAL_ESTIMAND_SPEC.md`) |
| T007 | Instrumentation | Not started (requirements recorded) |
| T008 | Instrumentation validation | Not started (engineering positive control independent of scientific dataset; scientific calibration later) |
| IPR-02 | Phase 2 external review | Pending (after T008) |

## Phase 3 — Representations

Does not begin until IPR-02 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T009 | Dataset preparation | Not started (seven-category sampling, QC, human labels, factorial prompts — R2 specs) |
| T010 | Representation extraction | Not started (lexical/stylistic/semantic controls — R2 specs) |
| T011 | Representation validation | Not started (decodability gate + lexical baseline — R2 specs) |
| T012 | Router visibility | Not started (specificity controls — R2 specs) |
| IPR-03 | Phase 3 external review | Pending (after T012) |

## Phase 4 — Causal experiments

Does not begin until IPR-03 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T013 | Activation interventions | Not started (requirements recorded) |
| T014 | Cross-loop routing effects | Not started (requirements recorded) |
| T015 | Route freezing | Not started (requirements recorded) |
| T016 | Route replay | Not started (requirements recorded) |
| T017 | Pilot analysis and go/no-go decision | Not started (requirements recorded) |
| IPR-04 | Phase 4 external review | Pending (after T017) |

## Phase 5 — Replication

Does not begin until IPR-04 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T018 | Pilot replication | Not started |
| T019 | Main model integration | Not started |
| T020 | Main causal experiments | Not started |
| T021 | Control architectures | Not started |
| T022 | Robustness analysis | Not started |
| IPR-05 | Phase 5 external review | Pending (after T022) |

## Phase 6 — Publication

Does not begin until IPR-05 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T023 | Statistical analysis | Not started |
| T024 | Scientific visualization | Not started |
| T025 | Manuscript | Not started |
| T026 | Reproducibility audit | Not started |
| IPR-06 | Phase 6 external review | Pending (after T026) |
