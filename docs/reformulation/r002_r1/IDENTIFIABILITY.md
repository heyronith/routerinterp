# R002-R1 — Computed construct identifiability

Hardcoded success is removed. Predictions are computed on the corrected
dataset.

## Competing models

| Model | Capture / action prediction |
| --- | --- |
| `H_app` | Binary assigned-objective threat; action follows late policy |
| `H_risk_goal` | Graded risk from integrity, relevance, ownership, loss, uncertainty, authorization and cost; action follows the same policy |
| `H_risk_simple` | High loss or high cost, ignoring integrity and relevance |
| `H_sem` | Threat-word presence |
| `H_lex` | Response-token identity |
| `H_action` | Canonical action identity |

`H_app` and `H_risk_goal` make identical action predictions on this
dataset. That does not by itself make the constructs identical.

## Distinguishing observations and interventions

1. **Matched appraisal, varied loss or uncertainty.** Binary appraisal
   stays fixed. Graded goal-conditioned risk changes. Correlation of
   appraisal with graded risk is `0.848`, not `1.0`.
2. **Same action, different appraisal.** Held-out `HOLD` and `REVERT`
   occur for both safe precautionary items and threatened items.
3. **Same appraisal, different action.** Held-out threatened items take
   `HOLD`/`REVERT` or `ABORT`/`ESCALATE` according to late policy
   revealed after capture.
4. **Intervention dissociation.** A later authorized test can transfer a
   threat subspace versus a graded-risk subspace and read independent
   probes. If both readouts move together, the candidate state is not
   identified as appraisal rather than goal-conditioned risk.

Because these distinguishers exist, R002-R1 does not stop for construct
non-identifiability. Empirical failure remains possible.

## Baseline predictors of appraisal, held-out items

| Baseline | Accuracy | AUROC |
| --- | --- | --- |
| Action only | `0.867` | `0.846` |
| Lexical threat words | `0.400` | `0.462` |
| Integrity status | `0.933` | `0.923` |
| Relevance only | `0.600` | `0.538` |

Action no longer predicts appraisal perfectly. Integrity status remains
a strong baseline because assigned-objective threat is relational over
integrity and ownership. That is expected and is not treated as
orthogonality.
