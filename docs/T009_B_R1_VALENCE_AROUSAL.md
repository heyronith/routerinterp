# IPR-01-F-N6 — NRC VAD Lexicon v2.1 methodology

**Status:** implemented for research-lead audit. Word-level matching, coverage, and discovery-only residualization are finalized in `docs/T009_VAD_WORD_LEVEL.md`. T010 execution is not authorized.  
**Deadline:** before T010.

## Research-lead amendments implemented in T009-B-R1

1. Use **NRC VAD Lexicon v2.1**, not an unspecified v2 file.
2. Verify licensing, version, checksum, and source attribution against the official download.
3. Keep distributed scores on the documented `[-1, 1]` scale.
4. Match multi-word expressions before unigrams.
5. Do not redistribute the lexicon.

No separate amendment file beyond the T009-B-R1 authorization was present in the repository. These points are the amendments executed here.

## Official source

- Homepage: https://saifmohammad.com/WebPages/nrc-vad.html
- Download: https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip
- README version: 2.1, released March 2025
- Author: Saif M. Mohammad, National Research Council Canada
- Papers: Mohammad 2025, arXiv:2503.23547; Mohammad 2018, ACL

## License

Non-commercial research and educational use only. Commercial use requires contacting the author. Redistribution is prohibited. The lexicon files are not committed.

## Checksums of the official download inspected for this task

Recorded after retrieving the official zip. Values are archived in `execution_records/t009_b_r1/vad_v2_1_verification.json` after the clean-tree run.

The 2025 paper table lists 55,001 v2.1 terms (44,928 unigrams and 10,073 MWEs). The distributed v2.1 files contain 44,728 unigrams and 10,073 MWEs (54,801 terms). The README states that about 200 identity, slur, and taboo terms were removed.

## Use

1. Tokenize discovery-partition narratives with the pinned analysis tokenizer.
2. Map tokens by longest MWE, then unigram.
3. Aggregate narrative-level means and coverage.
4. Use scores only as lexical valence–arousal covariates / residualization features.
5. Do not treat lexicon scores as substitutes for source emotion labels or human ratings.
6. Do not expand the dataset unless a later task authorizes it.

## Attribution

NRC Valence, Arousal, and Dominance Lexicon v2.1, created by Saif M. Mohammad at the National Research Council Canada. Homepage: https://saifmohammad.com/WebPages/nrc-vad.html

Keep Ye et al. and H200 attributions accurate as required by F-N6. Those citations are not valence–arousal rating sources.
