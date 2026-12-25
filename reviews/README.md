# Independent phase reviews

Mandatory external scientific and technical review gates sit at the end of each research phase. This directory holds the reviewer brief, the report template, and (when they exist) completed reports.

Do not create fictional completed reviews. Reports `reviews/IPR-01.md` through `reviews/IPR-06.md` are written only after an external reviewer inspects a specified commit.

## Schedule

| Gate | After task | Phase | Review focus | Status |
| --- | --- | --- | --- | --- |
| IPR-01 | T004 | 1 Foundation | Novelty, methodology, dataset design, and feasibility | **CLEARED** (final PASS in `IPR-01-FINAL.md`; original FAIL preserved in `IPR-01.md` Section A) |
| IPR-02 | T008 | 2 Instrumentation | Architecture mapping, instrumentation, and measurement correctness | **CLEARED** (verbatim review `IPR-02.md`; response `IPR-02-RESPONSE.md`) |
| IPR-03 | T012 | 3 Representations | Representation validity and confounding variables | APPROVE WITH CONDITIONS at `afc8170…`; NOT CLEARED; prospective FAIL numerical and relative-dose FAIL integrity preserved; IPR-03-A independent review archived at `reviews/IPR-03-A.md` (**FAIL — REMEDIATION REQUIRED**); T013–T016 exploratory campaign complete; T017 synthesis executed pending research-lead audit |
| IPR-04 | T017 | 4 Causal experiments | Causal evidence, statistical validity, and scaling justification | **FAIL — REMEDIATION REQUIRED** (original report archived at `reviews/IPR-04.md`; T017-R1 documentary corrections recorded; F1–F4 closure recomputation in `reviews/IPR-04-F1-F4-CLOSURE-VERIFICATION.md`; gate **NOT CLEARED**) |
| IPR-R1 | R003 | Reformulation methodology | Affect versus constraint identifiability | **REMEDIATE** preserved; final adjudication **STOP** archived at `reviews/IPR-R1-FINAL-ADJUDICATION.md`; R003-R1 recorded as design-stage non-identifiability |
| IPR-05 | T022 | 5 Replication | Replication, robustness, and alternative explanations | Disabled by terminal STOP |
| IPR-06 | T026 | 6 Publication | Manuscript claims and reproducibility | Disabled by terminal STOP; publication not authorized |

Additional technical gate (does not replace IPR-02):

| Gate | After | Focus | Status |
| --- | --- | --- | --- |
| ITR-01 | T005-S2-J | Huginn runtime / fidelity source agreement before T006 | **FAIL** at `f561e4b…` (`reviews/ITR-01.md`); remediations through R2-A archived; R3 policy + behavioral in progress; remediations re-review: `ITR-01-REREVIEW.md` / disposition `ITR-01-RESPONSE-R3.md` |

All six IPR reviews are initially pending until cleared.

## Submission procedure

1. Complete every implementation task in the phase. Each task still requires a research-lead audit.
2. Record the exact commit SHA to be reviewed.
3. Provide the external reviewer with `reviews/REVIEWER_BRIEF.md`, this README, `reviews/REVIEW_TEMPLATE.md`, `AGENTS.md`, `RESEARCH_PROTOCOL.md`, `ROADMAP.md`, and the repository URL plus commit SHA.
4. The external reviewer inspects the actual repository at that commit in **read-only** mode, including relevant code, configurations, tests, logs, artifacts, and primary literature.
5. The external reviewer returns the report to the research team. Cursor subsequently records the original report **verbatim** in GitHub as `reviews/IPR-0N.md` using `REVIEW_TEMPLATE.md`. The original reviewer text remains distinguishable from later research-team responses. External reviewers retain **read-only** repository access and must not push or edit the repository.
6. The research lead evaluates the findings and documents responses in the same file, without rewriting the original report.
7. Critical and Major findings must be resolved and independently verified. Missing essential evidence blocks progression.
8. The user retains final authority over research decisions and expenditure.
9. Only after the gate is cleared may the next phase begin. Publication release requires a cleared IPR-06.

## Progression rules

- Research-lead audits remain mandatory after every implementation task.
- An external research agent conducts an independent review after every phase.
- No subsequent phase begins until its preceding review gate is cleared.
- No publication release occurs until IPR-06 is cleared.
- Findings are classified as Critical, Major, Minor, or Advisory.
- Critical and Major findings must be resolved and independently verified before progression.
- Missing essential evidence blocks progression.
- Reviews must distinguish verified evidence from reported or inaccessible evidence.
- The external reviewer operates in read-only mode and incurs **$0** expenditure unless the user separately authorizes otherwise.
- Later implementation work remains unauthorized until its own research-lead approval; this governance file does not authorize T004 or subsequent tasks.
