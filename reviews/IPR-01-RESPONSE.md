# IPR-01 research-lead response (IPR-01-R1)

**Date:** 2026-12-13  
**Reviewed commit:** `9395445daed6a7f2cad2db6e267cceaac202e9df`  
**External report:** `reviews/IPR-01.md` Section A (verbatim; unchanged)  
**Design review:** `reviews/IPR-01-DESIGN.md` (verbatim; design opinion only, not gate clearance)  
**Gate decision:** **NOT CLEARED**

This file records research-lead dispositions separately from the external Section A text. It does not rewrite or soften the original findings or verdict.

## Scope of this response cycle

| Scope | Status |
| --- | --- |
| F1–F4 scientific methodology amendments | Authorized and implemented in IPR-01-R1 (documentation only) |
| F5 dataset/construct amendments | Deferred to IPR-01-R2 |
| F6 model strategy / compute policy | Deferred to IPR-01-R3 |
| F7–F9, F11, remaining F12 items | Deferred to later authorized tasks |
| F10 status consistency (T002-A / T004) | Corrected in IPR-01-R1 |
| Gate clearance | Not granted |

## Finding dispositions

### F1 · Routing specificity — Accept

Amend H1 and associated controls so affect-specific routing claims require evidence beyond generic perturbation magnitude. Incorporate design-review essential modifications: isotropic and covariance-shaped random ensembles; primary equal-L2 and secondary natural-SD scaling; natural-range bound on whole strength levels; natural correspondence against topic-matched routing contrasts; TVD as primary routing metric; router-alignment-matched controls as secondary geometric analysis.

Evidence: `RESEARCH_PROTOCOL.md` §§2, 8, 9, 10; `docs/CAUSAL_ESTIMAND_SPEC.md` §F1.

### F2 · Recurrent state and input reinjection — Accept

Primary intervention site is the carried state at the end of the recurrent core before the next iteration’s input injection (Huginn: reported layer 19, zero-based; verify in T006). Single-shot interventions; identical input encoding across primary causal conditions. Primary routing measurement window: early recurrent-core layers of the immediately following iteration (provisional: first three; verify in T006). Record injection retention diagnostic ‖Dδ‖/‖δ‖ without treating it as a nonlinear trajectory predictor. Input-dependence diagnostics act on the injected contribution with mean replacement; repeated ablation is a bottom-up dependence diagnostic, not spontaneous feedback. Matched injection/no-injection checkpoint comparison remains a later replication option.

Evidence: `RESEARCH_PROTOCOL.md` §§7–8; `docs/CAUSAL_ESTIMAND_SPEC.md` §F2.

### F3 · Controlled causal contrasts — Accept

Retain A–D. Define estimands B−A, C−A, B−C, D−A, and (B−C)−(D−A) as controlled intervention estimands, not automatic natural mediation. H2 requires meaningful evidence from both B−C and D−A relative to matched controls, with replay reproducing relevant aspects of the original downstream change. Primary clamp: indices and weights together; secondary: indices only. Window coverage provisional 80%. Recompute `tokens_per_expert` after clamp/replay. Difference-scale estimands primary. Identity checks and mandatory router-logit positive control required.

Evidence: `RESEARCH_PROTOCOL.md` §§7, 9, 10; `docs/CAUSAL_ESTIMAND_SPEC.md` §F3.

### F4 · Falsifiability and feedback direction — Accept

Independent discovery-trained representation probe, distinct from intervention-direction estimation. Sign decomposition of M(k)=B(k)−C(k) into odd and even components; only the odd component classifies reinforcement vs suppression. Two-sided control-relative test first, then directional classification. Stabilization is a separate secondary hypothesis. Equivalence bounds provisional 0.1–0.2 natural readout SD; finalize on validation before test access. Distinguish supported, contradicted, and inconclusive. Representation-validation failure remains feasibility limitation, not mechanism falsification.

Evidence: `RESEARCH_PROTOCOL.md` §§2, 9, 10; `docs/CAUSAL_ESTIMAND_SPEC.md` §F4.

### F5–F6 · Major — Accept in principle; deferred

Not amended in IPR-01-R1. Remain open Major findings blocking gate clearance.

### F10 · Minor — Accept; corrected here

- **T002-A:** status aligned to approved (commit `12eeeed134fd3b6981ff33441d693acc3e198450`) across protocol header and status tables.
- **T004:** research-lead audit outcome recorded: specification approved at reviewed foundation commit `9395445daed6a7f2cad2db6e267cceaac202e9df`. F5 construct amendments remain for IPR-01-R2 and do not silently alter the audited T004 baseline without a written amendment task.

### Remaining Minor / Advisory

F7–F9, F11, and residual F12 items are accepted in principle and deferred. The F3 positive-control requirement absorbs the essential F12 pipeline-control item into the F1–F4 instrumentation requirements for T006–T008 / T011–T017.

## Gate

**NOT CLEARED.** External FAIL verdict preserved. Phase 2 remains blocked until remaining Major findings are remediated and independently verified.
