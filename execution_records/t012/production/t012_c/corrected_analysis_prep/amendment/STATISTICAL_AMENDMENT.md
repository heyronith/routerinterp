# T012-C — Statistical Integrity Correction — Statistical amendment (post-result)

**Amendment ID:** `T012-C-STAT-01`  
**Baseline:** `4b523e2f95402a0935a61a35ed96421beeb46feb`  
**Status:** post-result correction; T012-B artifacts preserved immutable.

## Retired

- Pseudo-p Holm on CI-exclude-zero (`estimands.holm_bonferroni`)
- Post-hoc T012-B-MULT-01 patch (pseudo_p 0.01 on retrieved analyze)

## Replacement

- Topic-clustered tie-aware Spearman with percentile bootstrap CI
- Genuine two-sided bootstrap p = 2·min(P*(ρ*≤0), P*(ρ*≥0)), floor 1/(B+1)
- Holm–Bonferroni on bootstrap p across family size 9
  (3 prescribed contrasts × 3 layers)

## Scope vs T012-B Modal analyze

- All three contrasts × layers 8–10
- Full random + semantic direction ensembles (n=8)
- Confounders: TF-IDF PCs, previous-routing TVD, recurrence-depth, semantic PCA
- Temporal diagnostics reported (not negative controls)
- Discriminant-pattern failures reported (not suppressed)

## Execution

- Reuse existing routing traces; **no GPU re-extraction**
- Intensive corrected computation: Modal CPU only after owner authorization
- This prep spend: **$0**
