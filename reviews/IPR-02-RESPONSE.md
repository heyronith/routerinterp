# IPR-02 research-lead response

**Reviewed commit:** `c5124cdb34362a384a0423d37b63ec4e7c72d207`  
**External report file:** `reviews/IPR-02.md` (verbatim archive of the supplied review)  
**Research-lead verdict:** T008 **approved**. IPR-02 **PASS WITH NON-BLOCKING RECOMMENDATIONS**.  
**Gate decision:** **CLEARED** under the T009-A research-lead authorization. User retains final authority.

Section A is the external report in `reviews/IPR-02.md`. This file does not rewrite that text.

## Findings register

Severities, deadlines, and acceptance criteria below are taken from the archived review.

| ID | Severity | Finding | Deadline / gate | Acceptance criteria |
| --- | --- | --- | --- | --- |
| P2-F1 | Major | No representation-level positive control on the pretrained model | Before the first scientific intervention run (T013 pilot at latest) | Direction designed to move expert *e* at layers 8–10; ≥8 prompts; ≥3 doses; effect on expert-*e* mass exceeds ≥32 isotropic controls of matched *realized* norm; prompt-clustered 95% CI excludes 0; report survival through reinjection plus B−C, D−A, and the interaction |
| P2-F2 | Major | bf16 addition distorts small deltas; realized deltas were not archived | Before T013 | Archive realized delta norm and cosine with the intended direction for every intervention; pre-register a minimum dose with realized/requested norm ≥ 0.95 and cosine ≥ 0.95; match controls on realized deltas |
| P2-F3 | Minor | Positive-control output hardcodes `cpu_fixture_executed: true` and `pretrained_t008_validation_executed: false` | Next code change | Producing code derives the flags from verified execution context; historical artifacts preserved |
| P2-F4 | Minor | Prefix-cache limits: stale whitelist; exact-length keys; no intervention/clamp/replay support; only B=1 tested | Before using the cache in H1 | If H1 uses the cache, cached-state delta is bit-identical to uncached B at B=1 on ≥8 prompts; replace the exact-length whitelist with that test plus per-run spot checks |
| P2-F5 | Minor | Override validation loops per token with `.item()` CPU–GPU syncs | Before T013 costing | Costing and implementation account for the per-token sync path |
| P2-F6 | Minor | Tests that need network access grew from 6 to 28 (ITR-01-F9) | Housekeeping | Network tests remain skippable offline; count is tracked |
| P2-F7 | Advisory | Document that “route-mediated” means core-routing-mediated, and that the T008 floor is not a null | Causal spec | Causal spec states core-routing mediation and that the T008 floor is a determinism check, not a scientific null |

Also recorded in the review, not as P2 findings:

- ITR-01 F7, F8, and N1: resolved
- ITR-01 F6: controlled by batch-size-1; still applies if batching is enabled
- ITR-01 F5, F10, F11: open, non-blocking, unchanged

## P2-F3 producing-code status

T009-A-R1 and T009-B derive `cpu_fixture_executed` and `pretrained_t008_validation_executed` from execution context. T009-B further requires checkpoint provenance and Path-C runtime verification for pretrained flags. Architecture dimensions alone are insufficient. Historical T008-B JSON is preserved.

## Documentation bound by the review

- Route-mediated effects refer to recurrent-core routing.
- The deterministic numerical floor is not a scientific null distribution.
- Locked Path-C runtime and batch-size-one policy are preserved.

P2-F1 and P2-F2 remain mandatory gates before scientific intervention execution.
