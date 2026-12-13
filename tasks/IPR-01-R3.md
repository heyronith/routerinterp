# IPR-01-R3 — Model strategy, compute feasibility, and research records

## Prerequisite

IPR-01-R2 independently audited and approved.

Approved commit: `09104ba71628929a172ef29cd52d6ecb5dfb82b9`

## Objective

Specification-level remediation of **F6**, remaining **F9** architecture requirements, **F10** consistency, **F11** related-work record, and residual **F12** items. Keep IPR-01 formally **NOT CLEARED** pending independent re-review. Do not execute T005.

Budget: **$0**.

## Deliverables

| Deliverable | Path |
| --- | --- |
| Model specification | `docs/MODEL_SPEC.md` |
| Compute feasibility | `docs/COMPUTE_FEASIBILITY.md` |
| Related work | `literature/RELATED_WORK.md` |
| Model config | `configs/model.toml` |
| Compute config (H100/H200) | `configs/compute.toml` |
| This task record | `tasks/IPR-01-R3.md` |
| Protocol / roadmap / responses / README / CHANGELOG / research log | updated |

## Restrictions

Public source and metadata inspection only. No model-weight downloads, dataset preparation, GPU execution, Modal jobs, experimental implementation, or T005 execution. Do not redesign the budget system.

## Finding remediation mapping

### F6 — Model strategy and compute (Major)

| Requirement | Evidence |
| --- | --- |
| Remove Lee et al. from planned execution | `MODEL_SPEC` §1; protocol §3; `model.toml` |
| Huginn-500B for engineering, pilot, confirmatory | Same; stages by purpose/partitions/locks |
| 336B optional robustness only | `MODEL_SPEC` §7 |
| Tiny random Huginn fixture for cheap engineering | `MODEL_SPEC` §1 |
| Verify pins (Hub revision, checkpoint, manifest SHA, code commit, loader) | `MODEL_SPEC` §2; `model.toml` |
| H100 preferred / H200 fallback; Modal prices; compute.toml | `COMPUTE_FEASIBILITY`; `compute.toml` |
| Memory/cost estimates; retain $40 / $250–600 planning caps | `COMPUTE_FEASIBILITY` §§3–5 |
| Engineering + scientific pilot sequences | `MODEL_SPEC` §§5–6 |

### F9 — Architecture portion (remaining)

| Requirement | Evidence |
| --- | --- |
| Document prelude / core / coda, loop count, experts, injection, routers 8–19 | `MODEL_SPEC` §3 |
| Coda cannot feedback | Same |
| Empirical map reserved for T006 | Explicitly deferred |
| Unfused native inference; hooked vs unhooked | `MODEL_SPEC` §§3.4, 4 |

### F10 — Governance consistency

| Requirement | Evidence |
| --- | --- |
| Record R2 approval SHA | Protocol header; ROADMAP; this file |
| Align roadmap T005/T018/T019 with Huginn-only strategy | `ROADMAP.md` |

### F11 — Related work

| Requirement | Evidence |
| --- | --- |
| `literature/RELATED_WORK.md` with verified sources and untested deltas | Created |

### F12 — Residual advisories

| Requirement | Evidence |
| --- | --- |
| Batch-row state init; flip floor; positive control; identity; `tokens_per_expert` | `MODEL_SPEC` §4 |
| Name collision → pre-publication rename | `MODEL_SPEC` §8 |
| Matched control family documented, not auto-authorized | `MODEL_SPEC` §7 |

## Status

Independently audited and approved.

Approved commit: `308b13fd0039367561d3b571fc5e0687851dec4c`

**IPR-01 subsequently CLEARED** (final re-review PASS; see `reviews/IPR-01-FINAL.md`).
