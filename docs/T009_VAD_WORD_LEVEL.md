# NRC VAD v2.1 word-level matching, coverage, and residualization

**Status:** finalized for T010 readiness. T010 execution is not authorized.  
**Lexicon:** NRC VAD Lexicon v2.1. Not redistributed.

This note finalizes the rating-source use required by IPR-01-F-N6. License, version, checksum, and attribution remain those recorded in `docs/T009_B_R1_VALENCE_AROUSAL.md`.

## Matching

1. Tokenize each narrative at **word level**: alphabetic tokens, internal apostrophes retained, case-insensitive lookup.
2. Do **not** use the Huginn subword tokenizer for lexicon matching.
3. Match the longest multi-word expression first, then unigrams.
4. Keep scores on the distributed `[-1, 1]` scale. Do not rescale to `[0, 1]`.

## Coverage

Coverage is the fraction of **word tokens** covered by a scored unigram or MWE span:

\[
\text{coverage} = \frac{\text{covered words}}{\text{word tokens}}.
\]

An MWE match covers every word in that span. Span-count coverage is retained only as a diagnostic (`span_coverage`).

Narrative-level valence, arousal, and dominance means are computed over scored spans.

## Residualization

- Fit ordinary least squares with intercept on discovery narratives only.
- Covariates are narrative-level valence, arousal, and dominance, and may include coverage.
- Validation and test partitions are rejected at fit time.
- Residualized representation scores are development diagnostics, not substitutes for source labels or human ratings.

Implementation: `routerinterp.datasets.vad`.

## Attribution

NRC Valence, Arousal, and Dominance Lexicon v2.1, created by Saif M. Mohammad at the National Research Council Canada. Homepage: https://saifmohammad.com/WebPages/nrc-vad.html

Ye et al. and H200 remain unrelated to this rating source.
