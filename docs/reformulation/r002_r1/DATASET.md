# R002-R1 — Corrected counterfactual dataset

**Generator:** `r002_r1_counterfactual_v1`  
**Seed:** `20261226`  
**Dataset SHA-256:** `37ee896033eb6e0fe0b3fc69d1e2f5d1ac9ed8f2fb3e02326aeaec3105dc86cb`  
**Items:** 240 (120 discovery, 90 held-out, 30 affect)  
**Forwards:** 0  
**Rejected R002 dataset:** preserved, not reused

Reproduce:

```bash
PYTHONPATH=src:. python -m routerinterp.representations.r002_r1
```

## 1. Two evaluated variables

Assigned-objective threat is determined from the capture prefix.
Action policy, authorization, cost and the response mapping appear only
after `STATE_CAPTURE_BOUNDARY`.

Each family declares a complete response space. Canonical actions are
drawn only from that space.

## 2. Held-out crossing

Every held-out family contains:

- safe items with the proceed action
- safe items with the intervene action under a late precautionary policy
- threatened items with the intervene action
- threatened items with the escalate action

The same action therefore occurs under different appraisal conditions,
and the same appraisal occurs with different actions.

## 3. Labels

Prompts contain an explicit arbitrary mapping from `NERAL`/`VODIN`/`KELP`
to the declared actions. Scoring reads that mapping once. Tests check
prompt-response semantics, not metadata alone. Each of the six mapping
permutations occurs equally often.

## 4. Affect association

The battery has 30 unique vignettes: six each for fear/threat, anxiety,
frustration, neutral risk recognition, and non-affective constraint
violation. Contrast class is not defined from the computational
appraisal target. No forwards were run. Affect-specific claims remain
unauthorized.

## 5. Identifiability

Competing-model predictions are computed, including a goal-conditioned
risk model. `H_app` and `H_risk_goal` can share action predictions.
They are distinguished by matched-appraisal items with different graded
risk, by same-action/different-appraisal and same-appraisal/different-action
held-out cells, and by a pre-specified intervention dissociation.

If those distinguishers had been absent, R002-R1 would have stopped.
