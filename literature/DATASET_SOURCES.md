# Dataset sources

Notes for T004. Public documentation inspected 2026-12-13. No bulk dataset download performed.

## Primary source

- **Codrai, Ryan (2026).** *Emotion Probes Dataset.* Hugging Face. DOI: [10.57967/hf/8303](https://doi.org/10.57967/hf/8303). URL: https://huggingface.co/datasets/ryancodrai/emotion-probes
- **License (card):** CC BY 4.0 (`cc-by-4.0`), re-verify at pinned revision.
- **Pinned revision:** `720f2eb3173a77ca70ebef8ed091fc1844f70340`
- **In-scope files:** `expression/stories.parquet`, `expression/neutral_stories.parquet`
- **Out of scope for primary work:** deflection dialogue files
- **Attribution:** Cite Codrai for the dataset. Do **not** call this Anthropic’s original dataset.

## Methodological reference

- **Sofroniew et al. (2026).** *Emotion Concepts and their Function in a Large Language Model.* Transformer Circuits / Anthropic interpretability. https://transformer-circuits.pub/2026/emotions/index.html
- Archival HTML: https://arxiv.org/html/2604.07729
- Anthropic summary: https://www.anthropic.com/research/emotion-concepts-function
- Relevance: emotion-concept vectors from labeled stories; causal influence on model behavior; **no claim of subjective emotion**. Codrai’s dataset implements a synthetic story corpus in that methodological tradition.

## Verification performed in T004

| Item | Result |
| --- | --- |
| Hub card license metadata | `cc-by-4.0` |
| Emotion labels `desperate`, `calm`, `afraid`, `frustrated`, `anxious` | Present in documented 171-emotion list |
| Expression file paths | Present on `main` via HF tree API |
| LFS content OIDs | Recorded in `configs/dataset.toml` |
| Full parquet row audit | **Not performed** (no bulk download) |
| transformer-circuits full-page fetch | Payload too large for automated fetch; arXiv HTML / Anthropic summary inspected |

## Supplementary scenario literature (provisional adaptation pool)

Prefer licensed, citable vignettes over large original benchmarks. Concrete prompt text is deferred to later authorized tasks. Candidate families:

- Functional / misalignment-relevant contexts discussed in Sofroniew et al. (2026) (adapt; do not dump copyrighted appendices wholesale).
- Published agent evaluation and oversight-pressure scenarios with compatible licenses.
- Minimal original prompts only to complete counterbalance cells; mark provenance.

## Safety note

Supplementary evaluation remains simulated and offline. Do not construct datasets that train evasion of oversight or real destructive actions.
