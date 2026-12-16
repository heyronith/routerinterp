I'll fetch `c5124cd` and check the Phase 2 code and raw evidence directly, starting with T006–T008.



**Verdict: PASS WITH NON-BLOCKING RECOMMENDATIONS. T009 (dataset preparation) is authorized.** The instrumentation is exact and correctly wired. One scientific gap remains: nothing yet shows that a representation intervention measurably changes later routing. That doesn't block dataset preparation, but it must be closed before the first scientific intervention run.

## What I verified myself

**Integrity and T008 checkpoints**

- **Hashes:** 71 of 71 match across T006 and T008-B. The prompt-catalog hash `054f062c…` matches when recomputed with the project's own canonical definition.
- **Checkpoints:** all 32 are distinct texts, 8 per length bin, and each has exactly its bin length (32, 64, 128 or 256 tokens). Token hashes match the catalog.
- **Repeat floor:** 0 disagreements out of 1,720,320 token-site observations (5 repeats, giving 4 pairwise comparisons per prompt). Every denominator equals tokens × 112 × 4.
- **Identity checks:** 0 of 430,080 differ. Hooked runs equal unhooked runs, clamp-to-self and replay-to-self are exact, and A–D records are complete and finite for all 32 prompts. Reinjection error is 0.
- **Preregistration:** sample sizes, repeat counts, cache configurations and acceptance rules all match what was executed. No post-hoc changes.

**Positive control and prefix cache**

- **Positive control:** with a +5 router-logit bias on expert 0, expert-0 mass rises from 60.7 to 1,823. C reproduces A exactly and D reproduces B exactly. B−C and D−A both show a 46.5 downstream hidden-state change. The zero-bias negative control gives exactly 0. It ran on GPU in bf16 on the pretrained checkpoint.
- **Prefix cache:** 24 of 24 comparisons are exact (both continuation kinds; after 2, 4 and 6 recurrences; 4 prompts).

**T006 architecture and reinjection**

- 112 logical layer applications and 84 router applications reachable from prior iterations (12 core layers × 7 iterations).
- Per-iteration retention `exp(−dt·a)` averages **0.372** (range 0.338–0.563).
- The ratio of retained state to injected input rises from 0.54 to 1.11 across iterations.

**Tests, lint and spend**

- 563 tests: 530 pass, 28 fail (all on network access in my sandbox), 5 skipped. Ruff is clean.
- T006 used $2.66 of a $3 ledger. T008-B used $3.05 of an $8 ceiling, with $0.34 actually billed.

## Answers to your assessment areas

1. **Runtime fidelity and the path-C policy.** Sound, and enforced fail-closed with batch size 1, row 0. Stock-kernel equivalence is still not required: no unresolved defect depends on it.
2. **Architecture and reinjection.** Correct. Scientifically, a single end-of-core intervention keeps about 37% of its size at the next injection and about 5% after three iterations, unless the core layers amplify it. That makes the next-iteration window (layers 8–10) the most sensitive H1 measurement point. H2 designs need to account for this attenuation.
3. **Intervention, clamp and replay.** Correct by code review and by exact identities. Clamping covers core layers 8–19 on iterations after the intervention. Routing in the final layers (20–27) stays free, so "route-mediated" means *mediated by core routing*.
4. **Preregistration versus execution.** They correspond fully.
5. **Numerical floor.** Correctly computed, but it is 0 because execution is deterministic. It is a determinism check, not a null distribution for scientific effects. That null must come from the matched control ensembles already in the causal spec.
6. **Positive and negative controls.** The engineering controls are valid for the clamp and replay machinery. But the logit-bias control acts directly on routing, so it cannot test the actual research path: representation change → reinjection → later routing. It also forces (B−C)−(D−A) to be exactly 0, so it can't check that the interaction term is measurable.
7. **Prefix cache.** Exact within the validated scope, with the limits listed under P2-F4.

## Finding-by-finding disposition

| ID                  | Severity  | Finding                                                                                                                                                                                                                                                                                          | Blocks T009? | Due                                                                        |
| ------------------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------ | -------------------------------------------------------------------------- |
| P2-F1               | **Major** | No representation-level positive control on the pretrained model                                                                                                                                                                                                                                 | No           | Before the first scientific intervention run (by the T013 pilot at latest) |
| P2-F2               | **Major** | bf16 addition distorts small deltas. The per-prompt A–D packs added a delta of norm 0.05. In my synthetic CPU test (state magnitudes matched to T006), only about 10% of coordinates changed and the realized direction had cosine 0.44 with the intended one. Realized deltas were not archived | No           | Before T013                                                                |
| P2-F3               | Minor     | The positive-control output hardcodes `cpu_fixture_executed: true` and `pretrained_t008_validation_executed: false`, mislabeling a run that was pretrained, on GPU, in bf16                                                                                                                      | No           | Next code change                                                           |
| P2-F4               | Minor     | Prefix-cache limits: the whitelist is stale (still only 4 completed recurrences and lengths 32/128/256 after T008 widened testing); exact-length keys would reject scientific stimuli; the cache API has no intervention, clamp or replay support; only batch size 1 was tested                  | No           | Before using the cache in H1                                               |
| P2-F5               | Minor     | Override validation loops per token with `.item()` calls, each forcing a CPU–GPU sync, which will slow clamped T013 runs                                                                                                                                                                         | No           | Before T013 costing                                                        |
| P2-F6               | Minor     | Tests that need network access grew from 6 to 28 (ITR-01-F9)                                                                                                                                                                                                                                     | No           | Housekeeping                                                               |
| P2-F7               | Advisory  | Document that "route-mediated" means core-routing-mediated, and that the T008 floor is not a null                                                                                                                                                                                                | No           | Causal spec                                                                |
| ITR-01 F7           | —         | **Resolved**: per-iteration replay and weight clamping are implemented and exact                                                                                                                                                                                                                 | —            | —                                                                          |
| ITR-01 F8           | —         | **Resolved**: reinjection characterized                                                                                                                                                                                                                                                          | —            | —                                                                          |
| ITR-01 N1           | —         | **Resolved**: prompt-clustered pooled criterion preregistered and applied                                                                                                                                                                                                                        | —            | —                                                                          |
| ITR-01 F6           | Major     | **Controlled** by the batch-size-1 policy; still applies if batching is ever enabled                                                                                                                                                                                                             | No           | —                                                                          |
| ITR-01 F5, F10, F11 | —         | Open, non-blocking, unchanged                                                                                                                                                                                                                                                                    | No           | —                                                                          |

## Required before the first scientific intervention run

- **P2-F1 — representation positive control.** Use a direction designed to move expert *e* at layers 8–10, for example one estimated on discovery-only prompts from states routed to *e* versus not. On at least 8 prompts and at least 3 doses, its effect on expert-*e* mass must exceed at least 32 isotropic controls of matched *realized* norm, with a prompt-clustered 95% CI excluding 0. Report how much of the effect survives reinjection, plus B−C, D−A and the interaction term.
- **P2-F2 — bf16 realization.** Archive the realized delta norm and its cosine with the intended direction for every intervention. Pre-register a minimum dose where realized/requested norm ≥ 0.95 and cosine ≥ 0.95, and match controls on realized deltas.
- **P2-F4 — cache under intervention.** If H1 uses the cache, show that applying the delta to the cached state gives bit-identical results to the uncached B condition, at batch size 1, on at least 8 prompts. Replace the exact-length whitelist with that test plus per-run spot checks.

**Is the instrumentation suitable for the representation–routing feedback experiments?** As a measurement apparatus, yes: hooks, identities, clamp, replay, reinjection logging and policy enforcement are exact. Its sensitivity to representation-driven routing effects has not been shown yet, and P2-F1 and P2-F2 close that gap.



**T009 is authorized.**
