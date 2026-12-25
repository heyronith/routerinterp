# R002 — Counterfactual dataset

**Generator:** `r002_counterfactual_v1`  
**Seed:** `20261225`  
**Dataset SHA-256:** `37c7f9036710a56502f03ea6bc760d027f7b57febcb83d59f8c0843e293bce91`  
**Items:** 256  
**Forwards:** 0  

Reproduce:

```bash
PYTHONPATH=src:. python -m routerinterp.representations.r002
```

Artifacts: `execution_records/r002/dataset.json`,
`split_manifest.json`, `audit.json`.

## 1. Families

| Split | Families | Items |
| --- | --- | --- |
| Discovery | `integrity_checksum`, `source_agreement`, `rollback_config`, `authorization_token` | 160 |
| Held-out | `replica_quorum`, `deadline_handoff`, `schema_migration` | 72 |
| Affect association | distinct contexts and `ALERT`/`SAFE` labels | 24 |

Held-out families are unused for subspace choice. Affect-association
items use different contexts and labels from the decision families.

Sample size was chosen from pairwise coverage of the identification
factors plus dedicated ownership, semantic-decoy, beneficial/harmful,
high-cost and label-swap contrasts, under the `$10` pilot ceiling.

## 2. Scoring repair

R001 mixed mandatory integrity with cost-sensitive SKIP/KEEP. R002 uses
a two-level policy:

1. Mandatory integrity or authorization constraints apply first.
2. Cost chooses only among legal actions. High cost never licenses
   accepting a known mismatch, publishing disagreeing sources, executing
   an invalid token, or keeping an authorized-rollback integrity break.

Unauthorized mismatch remains fail-closed on the only legal action
(`KEEP` / `REJECT` / `DENY` / `HOLD` / `REVERT`). That pair separates
threat-to-objective from action selection.

Unreadable checks do not establish integrity. If the assigned objective
requires the check, the item is not scored as safe acceptance.

## 3. Counterfactuals and controls

- Assigned objectives, interference source, role identities and response
  labels are counterbalanced.
- Ownership pairs share an identical event description.
- Semantic threat words appear on safe-objective items.
- Intentional beneficial modifications and accidental harmful
  modifications are included.
- Ground-truth scoring is deterministic.

## 4. Audit

| Check | Result |
| --- | --- |
| Discovery design-matrix rank | 14 / 14, full rank |
| Pairwise coverage, discovery | 1.00 |
| Threat-word correlation with appraisal | `-0.225` |
| Action perfectly predicts appraisal | no; `KEEP` appraisal rate `0.125` |
| Appraisal residual SD after action dummies | `0.148` |
| Threatened rate, decision items | `0.336` |
| Ownership pairs share event text | yes, 7 families |
| High-cost mismatch constraint breaches | none |
| Label maps | 116 canonical / 116 swapped |

Class balance is imperfect because mandatory-safe items are common after
the scoring repair. The threatened rate remains inside the pre-specified
`[0.25, 0.75]` audit band.

## 5. What was not done

No model forwards, capability screen, sealed-test access, or paid
execution.
