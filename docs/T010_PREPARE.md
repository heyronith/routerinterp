# T010 representation extraction — implementation specification

**Status:** specification and planning only. Pretrained T010 extraction is **not authorized**. T010-A implements the extraction infrastructure; T010-A-R2 implements the executable runner; T010-A-R3 hardens production lifecycle safety. See `docs/T010_A_EXTRACTION.md`, `docs/T010_A_R2_RUNNER.md` and `docs/T010_A_R3_LIFECYCLE.md`.  
**Expenditure for this prepare task:** `$0`. No GPU jobs.

## Scope when later authorized

Extract discovery-partition representations for the amended primary constructs **desperation** and **relaxation**, retaining calmness as the same-quadrant discriminant. Default loaders remain discovery-only. Sealed test narratives stay sealed. Validation narratives are not used for direction estimation.

Preferred extraction set:

- 840 discovery primary narratives
- up to 120 discovery denoising neutrals, stored separately from primary evaluation contrasts

Token policy for planning uses a conservative **256** tokens per narrative. Local discovery word counts are 111–157 words (median 142). Test lengths were not inspected.

## Sites and artifacts

- Primary site: carried state at the end of the recurrent core (reported Huginn layer 19).
- Planning capture: last-token residual at that site, plus optional per-iteration end-of-core last-token residuals (8 recurrences).
- Summary-first logging. Do not dump full activation tensors for every narrative.
- Record git SHA, model revision, dataset hash, config, seeds, run id, logs, artifact hashes, and measured cost.

## Storage estimates

`model_dim = 1536`, bf16 (2 bytes), 960 narratives if denoising neutrals are included.

| Artifact | Estimate |
| --- | ---: |
| Last-token end-of-core | 960 × 1536 × 2 = **2.95 MB** |
| Per-iteration end-of-core last token (8) | **23.6 MB** |
| All 12 core layers, last token, 8 iterations | **283 MB** |
| Full token × layer tensors | not planned |

Host RAM planning remains ≥32–64 GiB. Weights remain ~16.36 GiB on disk.

## Runtime estimates

Basis: T008-B L40S hooked throughput **671.52 tokens/s** (`execution_records/t008_b/throughput_memory.json`).

- 960 × 256 / 671.52 ≈ **366 s** GPU forward time.
- Planning overhead multiplier **4×** for load, hooks, serialization, and failed starts ≈ **24 min**.
- L40S list price **$1.99/hour**. GPU-only compute ≈ **$0.20**; with overhead ≈ **$0.81**.

These are planning estimates, not a T010 measurement.

## Compute budget

| Item | Value |
| --- | --- |
| Authorized now | **$0** |
| Proposed T010 ceiling if later approved | **$2.00** |
| Phase 3 planning ceiling | **$7.00** |
| GPU | L40S, Path C, B=1 |
| Fail-closed authorization | required before any spend |

The proposed ceiling is not authorization. User approval is required before any paid job.

## Out of scope for T010 prepare

No model download, no extraction run, no T011 validation, no scientific interventions, no test access, no dataset rewrite.
