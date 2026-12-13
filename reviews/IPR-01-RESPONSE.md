# IPR-01 research-lead response

**Date:** 2026-12-13  
**Reviewed commit:** `9395445daed6a7f2cad2db6e267cceaac202e9df`  
**External report:** `reviews/IPR-01.md` Section A (verbatim; unchanged)  
**Design review:** `reviews/IPR-01-DESIGN.md` (verbatim; not gate clearance)  
**Gate decision:** **NOT CLEARED** (pending independent re-review)

This file records research-lead dispositions separately from external Section A.

## Remediation cycles

| Scope | Status |
| --- | --- |
| F1–F4 | IPR-01-R1 **approved** (`65128471ce3db000c62d80b0a96c0c4ac807c3fd`) |
| F5, F7, F8, F9-representation | IPR-01-R2 **approved** (`09104ba71628929a172ef29cd52d6ecb5dfb82b9`) |
| F6, F9-architecture, F10, F11, residual F12 | IPR-01-R3 implemented (docs); pending audit |
| Gate clearance | Not granted until independent re-review |

## Finding dispositions

### F1–F5, F7, F8 — Accept; remediated in R1/R2 (approved)

### F6 · Model strategy and compute — Accept; remediated in R3 (docs)

Remove Lee et al. from planned execution. Huginn-500B for engineering, scientific pilot, and confirmatory stages (distinguished by purpose/partitions/locks). Optional 336B robustness only. Tiny random Huginn fixture for cheap engineering. Independently verified Hub revision `f1321d5…`, checkpoint `checkpoint_0119210`, `manifest_sha256` `9737e916…`, code `755c7b3…`, loader `load_native_model`. H100 preferred / H200 fallback; Modal prices re-verified; `compute.toml` updated. Cost estimates and $40 / $250–600 planning caps retained (not authorization).

Evidence: `docs/MODEL_SPEC.md`, `docs/COMPUTE_FEASIBILITY.md`, `configs/model.toml`, `configs/compute.toml`, protocol §3, `tasks/IPR-01-R3.md`.

### F9 · Recurrent-core scope — Accept; documentation complete pending T006 empirics

Representation gate (R2) + architecture documentation (R3): prelude 0–7, core 8–19 × 8 iters, coda 20–27; only 8–19 can feedback; native inference unfused; hooked vs unhooked. Empirical instrumented map remains T006.

### F10 · Governance — Accept; R2 approval recorded; roadmap T005/T018/T019 scopes updated

### F11 · Related work — Accept; `literature/RELATED_WORK.md` created

### F12 · Advisories — Accept; recorded in R3

Batch-row state init, flip floor, positive control, identity, `tokens_per_expert`, matched controls (not auto-authorized), pre-publication rename for RouterInterp name collision.

## Gate

**NOT CLEARED.** External FAIL verdict preserved. Independent re-review required before Phase 2.
