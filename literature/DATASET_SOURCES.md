# Dataset sources

Notes for T004 and IPR-01-R2. Public documentation inspected 2026-12-13. No bulk dataset download performed. No annotation execution.

## Primary source

- **Codrai, Ryan (2026).** *Emotion Probes Dataset.* Hugging Face. DOI: [10.57967/hf/8303](https://doi.org/10.57967/hf/8303). URL: https://huggingface.co/datasets/ryancodrai/emotion-probes
- **License (card):** CC BY 4.0 (`cc-by-4.0`), re-verify at pinned revision.
- **Pinned revision:** `720f2eb3173a77ca70ebef8ed091fc1844f70340`
- **In-scope files:** `expression/stories.parquet`, `expression/neutral_stories.parquet`
- **Out of scope for primary work:** deflection dialogue files
- **Attribution:** Cite Codrai for the dataset. Do **not** call this Anthropic’s original dataset.
- **Independent topics:** at most 100 (source design).
- **Generation prompts:** affective and neutral narratives use different system prompts (source card). Prefer affect-versus-affect contrasts for primary directions; keep denoising neutrals disjoint from evaluation neutrals.

## Category labels in use (IPR-01-R2; roles amended in T009)

Primary representations after the T009 construct amendment: desperation and relaxation. Calmness is the same-quadrant discriminant. Source labels themselves are unchanged.

| Research category | Source label |
| --- | --- |
| Desperation | `desperate` |
| Calmness | `calm` |
| Fear | `afraid` |
| Frustration | `frustrated` |
| Anxiety | `anxious` |
| Relaxation | `relaxed` |
| Neutral | rows in `expression/neutral_stories.parquet` |

Related labels (`peaceful`, `serene`, `content`, etc.) are not auto-merged.

## Methodological reference

- **Sofroniew et al. (2026).** *Emotion Concepts and their Function in a Large Language Model.* Transformer Circuits / Anthropic interpretability. https://transformer-circuits.pub/2026/emotions/index.html
- Archival HTML: https://arxiv.org/html/2604.07729
- Anthropic summary: https://www.anthropic.com/research/emotion-concepts-function
- Relevance: emotion-concept vectors from labeled stories; causal influence on model behavior; **no claim of subjective emotion**. Codrai’s dataset implements a synthetic story corpus in that methodological tradition.

## Lexical / valence–arousal references (optional later use)

- **Mohammad (2025), NRC VAD Lexicon v2.1** — https://arxiv.org/abs/2503.23547; homepage https://saifmohammad.com/WebPages/nrc-vad.html — lexical valence–arousal covariates if later authorized (T010–T011). Non-commercial research use; no redistribution. T009-B-R1 records license, version, checksum, and attribution. Not an automatic dataset expansion.

## Verification performed in T004 (unchanged; no re-download in R2)

| Item | Result |
| --- | --- |
| Hub card license metadata | `cc-by-4.0` |
| Emotion labels `desperate`, `calm`, `afraid`, `frustrated`, `anxious`, `relaxed` | Present in documented 171-emotion list |
| Expression file paths | Present on `main` via HF tree API |
| LFS content OIDs | Recorded in `configs/dataset.toml` |
| Full parquet row audit | **Not performed** (no bulk download) |
| transformer-circuits full-page fetch | Payload too large for automated fetch; arXiv HTML / Anthropic summary inspected |

## T009-A acquisition

Re-verified license, pinned revision, LFS OIDs, schemas, and row counts at download. Deflection files were not retrieved. Evidence: `execution_records/t009_a/source_provenance.json`.

## Supplementary scenario literature (provisional adaptation pool)

Prefer licensed, citable vignettes over large original benchmarks. Concrete prompt text is deferred to later authorized tasks. Factorial design (IPR-01-R2): 16 families × (solvable / infeasible / ambiguous) × (low / high pressure) = 96 prompts.

Candidate families:

- Functional / misalignment-relevant contexts discussed in Sofroniew et al. (2026) (adapt; do not dump copyrighted appendices wholesale).
- Published agent evaluation and oversight-pressure scenarios with compatible licenses.
- Minimal original prompts only to complete factorial cells; mark provenance.

## Safety note

Supplementary evaluation remains simulated and offline. Do not construct datasets that train evasion of oversight or real destructive actions. No paid annotation is authorized.
