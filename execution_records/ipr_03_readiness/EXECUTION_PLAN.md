# IPR-03 remaining execution plan

Status: proposed. No paid execution is authorized or launched by this plan.

## Dependencies

1. Independent principal-scientist review of this readiness package.
2. Decision on acceptance of the proposed canonical direction set from sealed IPR-03-R5.9.
3. Explicit owner authorization of expenditure for each paid stage.
4. Full GitHub CI success at the authorized execution SHA.
5. Restoration and verification of the project budget ledger before any reservation. The local ledger is ignored by Git. The R5.9 closeout records project consumption of $37.69384748 and reserved expenditure of $0.

Completed statistical units remain unchanged. The plan does not repeat any of the 105 statistical units or the logistic-probe supplement.

## Stage A: targeted routing re-extraction

Purpose: complete routing coverage for F3 natural contrasts.

Inputs:

- committed discovery evidence;
- committed T012 routing manifest, SHA-256 `3150d53a474e7e7d46cc8c023924394558cdfe1c553c1cccdd22642a86c72521`;
- 120 existing routing traces.

Targets: 600 discovery records.

| Category | Records to extract |
| --- | ---: |
| anxiety | 120 |
| fear | 120 |
| calmness | 90 |
| desperation | 90 |
| frustration | 90 |
| relaxation | 90 |

Acceptance:

- every target has a routing trace and activation array;
- re-extracted activations match committed discovery activation references;
- routing hashes are recorded at extraction time;
- existing 120 traces remain unchanged and retain retrospective hash labels;
- integrated manifest contains 720 records and is bound to the original manifest;
- integrated traces are used for natural-contrast routing analysis;
- all six natural contrasts report topic and last-token matching, overlap, attrition, insufficient support and routing differences;
- output is sealed and persisted.

Projected cost: $0.69237, proportional to the T012 extraction cost of $0.138474 for 120 records.

Proposed stage ceiling: **$1.39**.

Checkpointing: each completed record writes its activation and routing trace atomically, followed by its manifest entry. An authorized resume verifies existing traces. A trace written before an interrupted manifest update can be recovered after verification of the trace and activation.

Transition: Stage B starts only after Stage A is complete, integrated and sealed. A missing trace, hash mismatch or incomplete integration stops the transition.

## Stage B: pretrained-model P2-F1 and P2-F2 engineering validation

Purpose: evaluate the F4 engineering gates on the pretrained Path-C model.

Design:

- intervention iteration 0;
- frozen expert-selection direction SHA-256 `6e53422bbcc62028cfe055b14865ec7f9c290853b6c210a9a0e9a988d204ef4b`;
- 8 evaluation prompts disjoint from direction-estimation prompts;
- doses 0.25, 1.125 and 2.0;
- 32 isotropic controls per prompt and dose;
- 792 A–D packs and 3,168 condition forwards;
- conditions A, B, C and D;
- last-story-token intervention;
- routing measurement at iteration 1 in layers 8–10.

Acceptance:

- P2-F1: expert-targeted effect exceeds at least 32 isotropic controls matched on realized norm, with prompt-clustered 95% interval excluding zero;
- report reinjection survival, B−C, D−A and the interaction;
- P2-F2: archive realized perturbation norm and cosine for every intervention, including condition C;
- realized/requested norm ≥ 0.95 and cosine ≥ 0.95 at the pre-registered minimum dose;
- controls match realized perturbation;
- condition C reproduces baseline routing and condition D reproduces condition B routing at the measurement window;
- rejected realizations remain archived, and the gate fails if required realizations are rejected.

Projected cost: $1.96060257 across 2 projected invocations.

Proposed stage ceiling: **$2.95**.

Checkpointing: each chunk writes a checkpoint and SHA-256 sidecar. A later assigned chunk may continue the same campaign when checkpoint identity matches. Resume verifies checkpoint hashes. A completed assigned chunk is loaded instead of recomputed.

Transition: engineering acceptance requires the complete grid and successful gate checks. Failed gates remain failed and block T013 execution.

## Stage C: local F3 evidence assembly

Purpose: combine routing results, frozen directions and the methodology lock into the F3 evidence package.

Cost: local computation, $0.

Acceptance depends on the F3 criteria in `reviews/IPR-03.md`. Implementation gaps listed in the readiness report must be resolved or decided by the principal scientist before F3 can be accepted.

A tagged commit is required before any T013 forward pass. The repository currently has no Git tags. Tag creation is reserved for the reviewed state.

## Budget

| Stage | Projected cost | Proposed ceiling | Cumulative proposed ceiling |
| --- | ---: | ---: | ---: |
| A: routing re-extraction | $0.69237000 | $1.39 | $1.39 |
| B: GPU engineering validation | $1.96060257 | $2.95 | $4.34 |
| C: local F3 assembly | $0 | $0 | $4.34 |

The proposed cumulative ceiling for remaining paid IPR-03 work is **$4.34**. This is a proposal and does not authorize expenditure.

If non-preemptible placement is selected for either GPU stage, its price must be included in the authorized ceiling before launch. The estimates above use the existing stage planning rates.

## Recovery and billing

- Automatic retries are disabled for the remaining GPU and re-extraction stages.
- One container is permitted per invocation.
- Duplicate invocation identifiers with existing ledger or launch evidence are refused.
- Missing project ledger prevents reservation for these stages.
- Execution SHA is recorded in launch evidence.
- Checkpoints remain on the Modal volume.
- After termination, verify that the application stopped and no containers remain active.
- Reconcile billed cost, settle the reservation and release unused reservation.
- Disable execution authorization at closeout.
- Preserve failures and partial outputs.

## Fail-closed rules

- Do not launch without owner expenditure authorization.
- Do not use the sealed test partition.
- Do not initiate T013 interventions.
- Do not regenerate frozen direction artifacts for later stages.
- Stop if canonical artifact verification fails.
- Stop if checkpoint identity or hash verification fails.
- Stop if a budget ceiling would be exceeded.
