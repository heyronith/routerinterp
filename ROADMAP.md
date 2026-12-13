# Roadmap

**Status:** T003 family approved (`55a89983054b2dd4c9c020cf8fccd8134639ead3`). T004 approved (`9395445daed6a7f2cad2db6e267cceaac202e9df`). IPR-01-R1 approved (`65128471ce3db000c62d80b0a96c0c4ac807c3fd`). IPR-01-R2 approved (`09104ba71628929a172ef29cd52d6ecb5dfb82b9`). IPR-01-R3 implements F6/F9-architecture/F11/F12 documentation. IPR-01 gate **NOT CLEARED** pending independent re-review.

**Source:** Research-lead specifications through IPR-01-R3. Do not independently add, reorder, or expand implementation tasks T001–T026. Independent phase review gates (IPR-01–IPR-06) are mandatory governance, not additional scientific tasks.

Paid compute is not authorized. No paid annotation is authorized. T005 and later tasks must not begin until independently approved. No subsequent phase begins until its preceding IPR gate is cleared. Model strategy is Huginn-500B-only for engineering/pilot/confirmatory stages (`docs/MODEL_SPEC.md`).

## Independent phase review gates

| Gate | After | Focus | Status |
| --- | --- | --- | --- |
| IPR-01 | T004 | Novelty, methodology, dataset design, and feasibility | **NOT CLEARED** (FAIL at `9395445`; R1–R3 remediations filed; pending re-review) |
| IPR-02 | T008 | Architecture mapping, instrumentation, and measurement correctness | Pending |
| IPR-03 | T012 | Representation validity and confounding variables | Pending |
| IPR-04 | T017 | Causal evidence, statistical validity, and scaling justification | Pending |
| IPR-05 | T022 | Replication, robustness, and alternative explanations | Pending |
| IPR-06 | T026 | Manuscript claims and reproducibility | Pending |

No publication release occurs until IPR-06 is cleared.

## Phase 1 — Foundation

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
| IPR-01 | Phase 1 external review | Filed; **NOT CLEARED** |
| IPR-01-R1 | F1–F4 methodology remediation | Approved (`65128471ce3db000c62d80b0a96c0c4ac807c3fd`) |
| IPR-01-R2 | F5/F7/F8/F9-representation remediation | Approved (`09104ba71628929a172ef29cd52d6ecb5dfb82b9`) |
| IPR-01-R3 | F6/F9-architecture/F11/F12 model–compute–records | Implemented (docs only); pending research-lead audit |

## Phase 2 — Instrumentation

Does not begin until IPR-01 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T005 | Huginn-500B integration (native xLLM load; integrity; smoke; optional tiny random fixture) | Not started — **replaces Lee et al. pilot integration** |
| T006 | Architecture mapping (empirical 8/12/8 map; cross-iteration routers; site verification) | Not started |
| T007 | Instrumentation (hooks; injection records; clamp/replay; `tokens_per_expert`) | Not started |
| T008 | Instrumentation validation (hooked=unhooked; flip floor; identity; engineering positive control; throughput) | Not started |
| IPR-02 | Phase 2 external review | Pending (after T008) |

## Phase 3 — Representations

Does not begin until IPR-02 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T009 | Dataset preparation | Not started |
| T010 | Representation extraction | Not started |
| T011 | Representation validation (end-of-core decodability gate) | Not started |
| T012 | Router visibility | Not started |
| IPR-03 | Phase 3 external review | Pending (after T012) |

## Phase 4 — Causal experiments

Does not begin until IPR-03 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T013 | Activation interventions | Not started |
| T014 | Cross-loop routing effects | Not started |
| T015 | Route freezing | Not started |
| T016 | Route replay | Not started |
| T017 | Pilot analysis and go/no-go (same Huginn-500B; sealed test locked) | Not started |
| IPR-04 | Phase 4 external review | Pending (after T017) |

## Phase 5 — Replication

Does not begin until IPR-04 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T018 | Pilot replication / robustness on Huginn-500B (seeds, subsets; not a second pretrained “main” model) | Not started — **scope updated under R3** |
| T019 | Optional within-architecture robustness (e.g. Huginn 336B) if authorized — not duplicate main-model integration | Not started — **scope updated under R3** |
| T020 | Main confirmatory causal experiments on Huginn-500B (if not completed under T017 locks) | Not started |
| T021 | Control architectures (middle±injection, dense Huginn, MoE-FF112; prioritize after pilot) | Not started |
| T022 | Robustness analysis | Not started |
| IPR-05 | Phase 5 external review | Pending (after T022) |

## Phase 6 — Publication

Does not begin until IPR-05 is cleared.

| ID | Task | Status |
| --- | --- | --- |
| T023 | Statistical analysis | Not started |
| T024 | Scientific visualization | Not started |
| T025 | Manuscript (include pre-publication rename decision) | Not started |
| T026 | Reproducibility audit | Not started |
| IPR-06 | Phase 6 external review | Pending (after T026) |
