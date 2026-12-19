# T012-D — Comprehensive Statistical and Execution Remediation — Statistical amendment (frozen before recomputation)

**ID:** `T012-D-STAT-01`
**Baseline:** `45455d89bbf69eccc61e949a8c04e3d4fd4645b5`
**Authoritative protocol commit:** `b9457e3dcf5566f6e6c251ae46800e2f80b991ca`
**Framing:** post-result **exploratory** remediation (IER-02 F1–F11).

## Sample

- Canonical `contrast_mask_and_labels` for all primary/control/diagnostics
- Expected n: 120 / 120 / 60; 15 topics; 7 source transitions
- Discovery site-mean TVD baselines on prescribed 120-record pilot

## Primary adjusted estimand

Rank regression of next-iteration routing TVD on current projection with
within-t tie-aware ranks, topic×iteration FE, 8 TF-IDF PCs, previous-routing
TVD. Texts required (fail-closed). Rank deficiency explicit.

## Inference

- Primary: null-restricted wild cluster bootstrap-t (topic clusters)
- Sensitivity: Freedman–Lane whole-record trajectory permutation within topic
- Holm across 9 tests; descriptive topic-clustered CIs; leave-one-topic-out
- Calibration failures → inconclusive (not significant)

Method selection is not conditioned on genuine association results.
