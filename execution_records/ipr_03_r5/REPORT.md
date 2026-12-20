# IPR-03-R5 — Final Production Integration

Baseline: `35263eb8b6ad3d5b8d2dfa9423161136a9616cc2`

Preparation budget: $0. No Modal job was launched. Paid authorization remains disabled. Both accepted hardware benchmarks were preserved and were not repeated.

## CPU production analysis

- The CPU worker aggregates hash-bound unit and chunk checkpoints. Direction export and artifact locking occur only after every unit of the frozen workload is present and verified.
- The frozen workload is 15 contrasts across iterations 0, 1, 2, 3, 4, 5 and 7: 105 units. Production requires 2,000 bootstrap replicates and at least 200 permutations.
- Checkpoint bindings record input hashes, resampling counts, selected iteration and seeds. Corrupted checkpoints, duplicate units, unexpected units and incomplete workloads are refused.
- An incomplete assigned chunk writes progress and leaves direction export and artifact locking unperformed.
- Units execute through `ProcessPoolExecutor`.
- Production inputs can be loaded from the validated R4.2 benchmark packaging.
- Fold-local TF-IDF and bag-of-words matrices are reused when their text inputs and folds are identical. A local comparison on `desperation_versus_anxiety`, iteration 0, with 8 bootstrap replicates and 2 permutations produced identical outputs: `optimization_equivalence.json`.
- Production lexical controls use activations at the selected intervention iteration. Seeds use SHA-256 of the construct and iteration. Each retained control has a positive topic-held-out lexical predictability value. Local checks produced 32 directions for each primary construct at iterations 0 and 1: `lexical_control_local_check.json`.
- Checkpoint manifest updates use a cross-process file lock because process workers write checkpoints concurrently.

## GPU engineering

- Production GPU execution authenticates discovery activations against the committed evidence manifest and authenticates routing labels against T012 routing traces whose activation and text hashes match the committed routing manifest.
- Evaluation prompts use committed discovery token sequences. Production refuses missing token batches. Arbitrary token fallback remains available only to an explicitly supplied fixture model.
- Direction-estimation records and engineering evaluation prompts are required to be disjoint by record identity and token sequence.
- The P2-F1/P2-F2 campaign, realized-norm matching and A–D packs are retained.
- Each dose archives per-prompt and per-control realized perturbations, expert masses, routing profiles and reinjection evidence. Each dose records paired prompt-level differences between treatment B−C and the mean of that prompt's isotropic controls.
- GPU resource planning uses the accepted retry measurements, including 44.428648441 seconds of model loading and the slowest measured rate of 0.762186345 seconds per forward at sequence length 202.

Unresolved: target expert 0 is not selected at the last story token in layers 8–10 at intervention iteration 0 in any of the 120 downloaded T012 traces. At iteration 1, it is selected for one record. The authenticated labels therefore lack the two classes required for target-direction estimation, and production refuses the label set.

## Natural routing contrasts

- Signed differences are computed from topic and last-token matched pairs.
- The measurement uses iteration `intervention_iteration + 1`, layers 8–10, and the last story token.
- Pair lists, unmatched records, insufficient-support cells, missing trace categories and pairs lacking traces are retained.
- Local check on downloaded traces: `matched_pair_routing_local_check.json`.
  - desperation versus frustration: 15 of 65 matched pairs have routing traces.
  - relaxation versus calmness: 30 of 108 matched pairs have routing traces.
  - relaxation versus frustration: 28 of 109 matched pairs have routing traces.
  - contrasts involving anxiety or fear have no routing traces for those categories.

## T012 routing trace audit

`routing_trace_local_audit.json` records a local audit of 243 files downloaded from `t012/T012-B-routing-extraction-pilot`: 120 routing JSON files, 120 activation arrays and 3 metadata files.

- All 120 manifest records were present.
- Categories: calmness 30, desperation 30, frustration 30, relaxation 30.
- No schema or integrity failures were found against manifest activation and text references.
- Anxiety and fear are absent.
- 600 discovery records in the six natural-contrast categories have no routing trace.
- Routing-file hashes in the audit were computed after extraction. They are retrospective audit hashes. The committed manifest contains no per-trace routing hashes, and these hashes are not original extraction-time seals.
- The volume-side audit on Modal is implemented in `modal_jobs/ipr03_r5_stages.py` and remains pending authorization.

Targeted re-extraction is required for the 600 natural-contrast records without traces. The T012 extraction cost was $0.138474 for 120 records, or about $0.69237 proportionally for 600 records. Proposed re-extraction ceiling: $1.39. It requires separate authorization.

## Lifecycle

- Stage launches use the R4.2-D lifecycle functions for launch, monitoring, termination and retrieval.
- Retrieved stage outputs are checked for nested directory resolution, worker seal and run identity.
- Initial billing is recorded as provisional.
- Final reconciliation requires a documented settlement recheck with at least two agreeing observations.
- Historical benchmark evidence is unchanged.

## Stages and resource envelopes

Details: `stage_resource_plan.json`.

| Stage | Command | Proposed ceiling |
| --- | --- | --- |
| CPU statistical analysis | `.venv/bin/python modal_jobs/ipr03_r5_stages.py --stage cpu_statistical_analysis --run-id <run-id> --reservation-usd <ceiling> --selected-iteration <iteration>` | $25.00 |
| GPU engineering validation | `.venv/bin/python modal_jobs/ipr03_r5_stages.py --stage gpu_engineering_validation --run-id <run-id> --reservation-usd <ceiling>` | $2.95 |
| Routing-trace audit | `.venv/bin/python modal_jobs/ipr03_r5_stages.py --stage routing_trace_audit --run-id <run-id> --reservation-usd <ceiling> --selected-iteration <iteration>` | $0.63 |
| Targeted routing re-extraction | separate proposal; no launch command authorized | $1.39 |

GPU projection: 3,168 forwards, 2 invocations, 2,753.81 seconds including model loading and a 10% checkpoint allowance, approximately $1.96. The checkpoint allowance is an assumption because checkpoint overhead was not separately timed.

CPU production duration at 2,000 bootstrap replicates and 200 permutations is unmeasured. The historical $25 envelope is retained.

All stage commands refuse execution while authorization is disabled.

## Pending acceptance

See `pending_acceptance.json`. IPR-03 remains uncleared. T013 and sealed-test access were not started.

## Expenditure

Preparation expenditure: $0. Ledger consumed total remains $29.60358935, with no reservations.
