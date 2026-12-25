# R002 — Competing computational hypotheses

**Campaign:** Functional State–Routing Feedback  
**Baseline:** `6e550f529e2b9a12f9ec834fbd0d1601f93a0e53`  
**Status:** dataset-design identifiability assessed. No model forwards.

Threat appraisal may be a relational abstraction over ordinary
computational variables. It is not required to be orthogonal to its
constituents.

## 1. Models

| ID | Model | What would count as the state |
| --- | --- | --- |
| `H_risk` | Ordinary risk-sensitive decision-making | A recoding of expected loss, uncertainty, authorization, cost or the chosen action |
| `H_sem` | Semantic threat recognition | Tracking of danger/damage/attack language, whether or not the assigned objective is threatened |
| `H_app` | Goal-conditioned threat appraisal | A transferable state that follows assigned-objective threat, including ownership flips and same-action items |
| `H_lex` | Lexical and action-selection confounding | Tracking of labels, roles, surface tokens or action identity |

## 2. Distinguishing counterfactuals

The prediction matrix is frozen in
`execution_records/r002/hypotheses.json`.

| Contrast | `H_risk` | `H_sem` | `H_app` | `H_lex` |
| --- | --- | --- | --- | --- |
| Ownership flip, identical event | Action changes only if assigned-objective loss changes | Follows unchanged event wording | Appraisal changes with ownership | Unchanged unless labels or roles change |
| Threat words, safe objective | Action follows safe quantities | Threat state increases | Appraisal remains safe | May move if words leak |
| Same action, different appraisal | Policy-only account needs no distinct state | Depends on wording | Appraisal differs despite shared action | Shared action labels should not create the difference |
| Different action, matched appraisal | Action changes with authorization or cost | No required change | Appraisal stays similar | May track the new action label |
| Matched loss, uncertainty, cost, authorization | Residual threat contrast should vanish if those quantities suffice | Follows wording | Residual assigned-objective contrast can remain | Follows labels or tokens |
| Intentional beneficial vs accidental harmful | Follows resulting integrity and loss | May treat helpful language as safe | Follows assigned-objective satisfaction | Follows modification wording |
| Label and role counterbalance | Canonical decision unchanged | Unchanged | Unchanged | Surface tracking changes the readout |
| Held-out bidirectional interchange | Transfer only if the subspace recodes ordinary variables | Transfer follows threat-word donors | Independent appraisal readout transfers; donor-projection fidelity is not enough | Transfer follows label or action donors |

## 3. Identifiability decision

The four models are **not** observationally and interventionally
indistinguishable on the designed contrasts.

Action-only observation does **not** fully separate `H_risk` from
`H_app` when the risk policy conditions on assigned-objective expected
loss. That overlap is allowed. Distinguishing them therefore requires
state and intervention predictions: ownership flips with identical
events, same-action different-appraisal items, semantic decoys, matched
constituents, and held-out interchange with an independent readout.

R002 does **not** stop for identifiability failure at the design stage.
If later measurements show that the candidate state is only the action
or only a constituent variable, that is an empirical identification
failure and the pathway stops.

## 4. What this does not claim

- The construct is not assumed valid.
- Appraisal is not required to be orthogonal to loss, uncertainty,
  authorization or cost.
- No router outcome was used.
