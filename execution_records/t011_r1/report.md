# T011-R1 — Corrected nested discovery analysis (final closeout)

**Outcome:** Detached Modal CPU run `ap-wn6tbR17CkeJ5czCDBbOzy` / `fc-01MA371Y6WGAP9RX4R1X6FSR1J` completed successfully. All 24 contrast-iterations and 4,800 permutation replicates are present. Original 16 checkpoint hashes unchanged. Scientific acceptance criteria met. No automatic retry. No T012. No sealed-test access.

## End-of-core probe feasibility

| Contrast | Probe AUROC | 95% CI low | Permutation p | Feasible |
|---|---:|---:|---:|---|
| desperation vs other affect | 0.9759 | 0.9599 | 0.0050 | yes |
| relaxation vs other affect | 0.9642 | 0.9470 | 0.0050 | yes |
| relaxation vs calmness | 0.8632 | 0.8131 | 0.0050 | yes |

## Discriminant validity (relaxation vs calmness, end-of-core)

- Probe AUROC `0.8632` exceeds TF-IDF `0.8055` and BoW `0.8091`.
- Paired probe−TF-IDF observed difference `0.0577` (topic-clustered 95% CI `[-0.0058, 0.1190]`).
- Residual probe after TF-IDF residualization AUROC `0.7465` (CI low `0.6813`).

## Lexical residualization (primaries, end-of-core)

- Desperation residual probe (TF-IDF) AUROC `0.6996` (CI low `0.6407`).
- Relaxation residual probe (TF-IDF) AUROC `0.6605` (CI low `0.6080`).

## Direction stability

- Primary desperation↔relaxation direction cosine by iteration: `{"0": -0.484553278402647, "1": -0.467538768560858, "2": -0.4480984967303682, "3": -0.4717811697652072, "4": -0.4989856159366284, "5": -0.5100412547315971, "6": -0.5285432313827919, "7": -0.5612700366341471}`.
- End-of-core cosine: `-0.561270`.

## Solver convergence

- Equivalence ok: `True`; max abs diff `0.0`; all tracked IRLS cases converged.

## Expenditure

- Planning ceiling: `$30.00`.
- Cumulative actual Modal billing (all T011-R1 apps today): `$12.191959`.
- Final app `ap-wn6tbR17CkeJ5czCDBbOzy`: `$3.174750`.
- Safeguard projected at completion: `$9.621178` (phase-aware; historical not double-counted).
- Ledger consumed on scientific completion.

## Provenance

- Launch commit: `b44046e1fd899842f63ed39b255b9099d29dd945`.
- Volume: `routerinterp-t011-r1`.
- Evidence: `execution_records/t011_r1/`.

Stop for independent audit.
