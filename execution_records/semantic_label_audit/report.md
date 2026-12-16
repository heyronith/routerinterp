# Semantic label audit — final scoring

Discovery subset of the existing T009 annotation sample. `n = 70` (10 per category). Partition: discovery only. No narratives were relabeled. The dataset was not modified. Acceptance thresholds were not lowered. Test narratives were not accessed. Budget `$0`. T010 was not started.

Rater mapping: ChatGPT = rater A; independent review agent = rater B. Category-specific Krippendorff α is one-versus-rest (`positive` iff the assigned label equals the category; `blend_ambiguous` is negative). Inferential intervals are topic-clustered bootstrap percentiles (`PCG64`, seed `20261213`, `n_boot = 2000`). Wilson intervals in `scores.json` are descriptive only.

## Integrity

| File | SHA-256 |
| --- | --- |
| `chatgpt_semantic_audit_ratings.csv` | `641984e5223fb94185498ac8d3efa0092b732dde6613a34a53db9c8125519bdd` |
| `independent_semantic_audit_ratings.csv` | `69e84b3a27ce02b85b99f702f4db82833dcfccefdc12d1811279bd68587887d6` |
| discovery `source_key.json` | `7d1072db7501f0c0f9e6efe9c5dda434ea175611560d9c38eb1ab1ce3d1f59d8` |
| blinded packet | `61e45cf72ac8c993c063524b03ca34929c7d35aec23789e531b96bcc5527b474` |

Both rating files remained byte-identical after scoring. Downloads copies matched the repository files. Each CSV has header `blind_id,label` and 70 complete labels in the response set. Identifiers match the discovery source key and the blinded packet.

Original CSVs are gitignored. Unchanged rating contents are archived in `ratings_archive.json`. Narrative text is omitted from committed evidence.

## Source-label agreement

| Reviewer | Overall | Topic-clustered 95% CI |
| --- | --- | --- |
| ChatGPT | 57/70 = 0.814 | 0.706–0.919 |
| Independent | 59/70 = 0.843 | 0.753–0.927 |
| Both match source | 56/70 = 0.800 | — |

Category-specific source agreement:

| Category | ChatGPT | Independent |
| --- | --- | --- |
| desperation | 0.90 | 0.90 |
| calmness | 0.60 | 0.60 |
| fear | 0.70 | 0.70 |
| frustration | 1.00 | 1.00 |
| anxiety | 0.60 | 0.80 |
| relaxation | 0.90 | 0.90 |
| neutral | 1.00 | 1.00 |

Calmness source-agreement topic-clustered CI is 0.286–0.900 for both reviewers.

## Reviewer-to-reviewer agreement

Exact agreement: 65/70 = 0.929 (topic-clustered 95% CI 0.855–0.986).

Category-specific exact agreement (both assign the category, among items where either did):

| Category | Rate |
| --- | --- |
| desperation | 0.90 |
| calmness | 1.00 |
| fear | 0.70 |
| frustration | 0.917 |
| anxiety | 0.667 |
| relaxation | 1.00 |
| neutral | 1.00 |

The five disagreements are fear/anxiety (3), desperation/anxiety (1), and `blend_ambiguous`/frustration (1). None of the reviewer disagreements are calmness versus relaxation.

## Krippendorff α

Overall nominal α = 0.917 (topic-clustered 95% CI 0.830–0.984).

One-versus-rest α:

| Category | α | Threshold |
| --- | --- | --- |
| desperation | 0.940 | 0.80 |
| calmness | 1.000 | 0.80 |
| relaxation | 1.000 | 0.80 |
| fear | 0.801 | 0.67 |
| frustration | 0.948 | 0.67 |
| anxiety | 0.768 | 0.67 |
| neutral | 1.000 | 0.67 |

All category-specific α checks met the frozen thresholds.

## Confusion matrices

Full 8×8 matrices are in `scores.json`:

- `confusion_rater_a_vs_b` (ChatGPT rows, independent columns)
- `confusion_rater_a_vs_source`
- `confusion_rater_b_vs_source`

## Calmness versus relaxation

Reviewers agreed with each other on every calmness and relaxation assignment. One-versus-rest α is 1.00 for both categories.

Against source labels, both reviewers produced the same pattern:

- source calmness labeled calmness: 6/10
- source calmness labeled relaxation: 4/10
- source relaxation labeled relaxation: 9/10
- source relaxation labeled calmness: 1/10
- both reviewers matched source on 15/20 calmness-or-relaxation items

The four source-calmness items labeled relaxation by both reviewers, and the one source-relaxation item labeled calmness by both reviewers, are listed in `calmness_relaxation.json`. This is source-label mismatch on calmness, with perfect reviewer concordance on the two labels. Claim narrowing remains a research-lead decision under the protocol rule that indistinguishable calmness/relaxation claims must be narrowed.

## Acceptance

Frozen thresholds from `configs/dataset.toml` `[human_label_validation]`:

- primary one-versus-rest α ≥ 0.80
- primary source agreement ≥ 0.80
- other one-versus-rest α ≥ 0.67

**Result: FAIL.** Calmness source agreement is 0.60 for ChatGPT and 0.60 for the independent reviewer, below 0.80. All other predefined checks passed. Failure requires research-lead review. Thresholds were not lowered.

## Qualitative findings

The independent review agent’s qualitative findings on lexical and stylistic confounds were requested for archive. No findings document accompanied the completed rating files. Rating CSVs contain only `blind_id` and `label`. The search record is in `qualitative_findings.json`. Findings were not invented.

## Scope

Stop for research-lead audit. Do not start T010 from this record.
