# IPR-01-F-N6 — proposed valence–arousal rating methodology

**Status:** T009-B proposal retained for provenance. T009-B-R1 implements the v2.1 amendments in `docs/T009_B_R1_VALENCE_AROUSAL.md`. T010 execution is not authorized.  
**Deadline:** before T010.

## Proposed source

NRC VAD Lexicon v2 (Mohammad, 2025), https://arxiv.org/abs/2503.23547.

This is the provisional source already named in `data/DATASET_SPEC.md` and `literature/DATASET_SOURCES.md`. An alternative source requires a written amendment before use.

## Proposed use

1. Tokenize discovery-partition narratives with the pinned analysis tokenizer.
2. Map tokens to NRC VAD v2 valence, arousal, and dominance scores where a lexicon entry exists.
3. Aggregate to narrative-level means and coverage (fraction of tokens with lexicon scores).
4. Use those scores only as lexical valence–arousal covariates / residualization features.
5. Do not treat lexicon scores as substitutes for source emotion labels or human ratings.
6. Do not expand the dataset with a wider auxiliary emotion sample unless a later task authorizes it.

## Discriminant analyses (T010–T012, not started)

- Compare target-affect directions with valence–arousal residualized representations.
- If target affect cannot be distinguished from generic valence–arousal or lexical content, narrow claims, including relaxation versus calmness.

## Attribution constraints

Keep Ye et al. and H200 attributions accurate as required by F-N6. Do not recast those citations as valence–arousal rating sources.

## Approval required

This note documents the proposed methodology. Research-lead approval is required before T010 uses NRC VAD v2.
