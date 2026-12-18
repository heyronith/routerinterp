# T011-R1 targeted audit addendum

**Commit binding:** `d63d71aeb219f87012a70149f84d42c613324ff7` (dirty).

Existing scientific results preserved. No permutation rerun, GPU jobs, threshold changes, sealed-test access, or T012.

## Primary relaxation direction on relaxation-versus-calmness

- End-of-core OOF AUROC: `0.6468055555555555`
- Topic-clustered 95% CI: `[0.57540625, 0.7190989583333334]`
- Lexical-adjusted (TF-IDF residual) AUROC: `0.54`
- Lexical-adjusted CI: `[0.47124479166666666, 0.6108368055555555]`

## Exports

- Full-discovery vs OOF projection ranges: `projection_ranges.json`
- OOF predictions with record/topic/fold IDs: `oof_predictions_with_record_ids.json`
- Solver convergence audit: `solver_convergence_audit.json`

## Session confound

See `docs/T011_R1_SESSION_CONFOUND_AND_REPRODUCIBILITY.md`.

Stop for independent audit.
