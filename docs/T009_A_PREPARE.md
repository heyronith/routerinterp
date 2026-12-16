# T009-A dataset preparation

`$0` local preparation. No model inference.

## Provenance

- Hub: `ryancodrai/emotion-probes`
- Revision: `720f2eb3173a77ca70ebef8ed091fc1844f70340`
- License: CC BY 4.0
- Files: `expression/stories.parquet`, `expression/neutral_stories.parquet`
- Deflection dialogues: not downloaded
- Evidence: `execution_records/t009_a/`

## Sampling

PCG64 seed `20261213`. 100 shared topics; 2 narratives per topic-category cell.

| Partition | Topics | Narratives |
| --- | ---: | ---: |
| Discovery | 60 | 840 |
| Validation | 20 | 280 |
| Test (sealed) | 20 | 280 |
| Denoising neutrals | discovery only | 120 |

Primary dataset hash: `e3af965e0abb1abc54a3816ddb5c1b1422ad7d171650d1a2d0a59f525adf01ce`

Test text is not reproduced here.

## Unresolved

- Human-rater availability and annotation execution.
- Supplementary prompt generation (separate review).
- Verbatim IPR-02 source report not filed.
- T009-A-R1 remediations: `docs/T009_A_R1_REMEDIATION.md`.
- T017/IPR-04 lock and T020 remain the first authorized test-text evaluation access.
