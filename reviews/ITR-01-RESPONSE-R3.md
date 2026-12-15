# ITR-01 research-lead disposition (ITR-01-R3)

**Date:** 2026-12-15  
**Baseline commit:** `ba430356f25baec3862d53f3a1403d08cf8ffdbf`  
**External remediations re-review archive:** `reviews/ITR-01-REREVIEW.md` (verbatim source pending if not yet supplied)  
**Authority:** Research-lead authorization ITR-01-R3 — Final Numerical Policy and Behavioral Validation

This file records research-lead dispositions separately from any external Claude remediations re-review text. It does not rewrite or soften external findings.

## A. Numerical results and criteria (preserved)

- All prior numerical results under ITR-01-R2 / ITR-01-R2-A remain archival evidence.
- Preregistered per-site 2× benign-floor acceptance criteria remain historically binding for those runs.
- Path C vs independent SDPA-flash fallback (path D) exact-zero PASS at R2-A is **not** reinterpreted; stock xLLM+FA2 kernel equivalence remains **uncleared**.

## B. Prospective retirement of the per-site 2× criterion

- The per-site 2× floor criterion is **prospectively retired** for future scientific contrasts under the locked numerical policy.
- Retirement is **not** a retroactive rewrite: comparisons that failed the 2× rule remain failed in the archive.
- A pooled statistical criterion must be **preregistered before T008** (see outstanding findings).

## C. Locked numerical policy (authorized)

- Path C: corrected parameter-dtype RMSNorm + exclusive SDPA `FLASH_ATTENTION`.
- BF16 pretrained weights with explicit RMSNorm parameter dtype assertions.
- PyTorch `2.6.0+cu124`, L40S, pinned checkpoint and execution image.
- Scientific execution initially at B=1, row 0.
- Identical sequence geometry, recurrent initialization, and numerical configuration across matched experimental conditions.
- No intervention batching or prefix-cache optimization until validated against the locked runtime.
- Regression tests must reject contrasts with mismatched batch shapes, row positions, or numerical policies.

## D. Bounded fidelity claim (authorized)

The implementation uses pretrained Huginn weights, source-verified computational semantics and an FA2-class BF16 runtime under a fixed numerical policy. Exact equivalence to stock xLLM CUDA kernels has not been established.

Batch-geometry sensitivity is distinct from numerical variability within the locked policy. Do **not** impose a universal 6% minimum detectable scientific effect.

## E. Behavioral carryover (authorized; ≤$3)

- 350 HellaSwag + 150 ARC-Easy (natural and frozen); Path C exclusively; choices at B=1.
- ≥99% agreement with archived predictions separately for HellaSwag, ARC natural, ARC frozen.
- Locally prepared, hash-verified inputs; validate dependencies and archived coverage before GPU.
- Preserve per-item NLLs, predictions, labels, coverage, numerical policy, and provenance.
- If any carryover gate fails: archive and stop. Full reruns decided later from the failed component using original S2-I tolerances.
- No stock xLLM installation, differential rerun, automatic retry, threshold relaxation, or T006.

## F. Outstanding findings (authorized)

| ID | Disposition |
| --- | --- |
| Pooled statistical criterion | Schedule preregistration before T008 |
| ITR-01-F5 | Retain as non-blocking |
| ITR-01-F6 | Escalate batch-geometry sensitivity to **Major** (deadline before any batched T008 data remains) |
| N2 | Record: isolated pretrained RMSNorm correction effect was not quantified |
| Stock FA2 event | Failed FA2 dependency installation probe — not a completed stock xLLM build attempt |
| Ledger vs billed | Authorization ledger consumption ≠ actual billed expenditure |

## G. Gate status

**ITR-01 remains uncleared for T006** until research-lead audit of ITR-01-R3 evidence. Path C vs stock kernels is still uncleared. Backend lock for later data follows research-lead audit of this task’s behavioral and policy artifacts.
