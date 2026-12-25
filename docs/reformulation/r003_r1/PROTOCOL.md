# R003-R1 — Frozen identification and validation protocol

**Status:** locked, not executed.  
**Forwards:** 0

## 1. Identification

Estimate rank-1 paired mean-difference directions:

- A: fear minus calm, hazard matched
- D: hazard present minus absent, impersonal
- C: constraint violated minus safe, unique prefixes

Independent L2-regularized linear readouts (`lambda = 1.0`) are fit on
the complementary discovery half. Even discovery indices estimate the
direction. Odd discovery indices fit the readout. Preprocessing is
discovery mean-centering and unit-L2 orientation. The site is the last
capture-prefix token at physical layer 19, iteration 0.

Affect is not discovered from constraint labels.

## 2. Semantic identification versus functional validation

Held-out A correspondence is semantic identification. Functional
validation uses held-out computational tasks whose objective
information and available actions are identical across fear and calm
contexts. The locked prediction is that a fear context increases
preference for the information-acquiring action. An incorrect decision
is a capability or scoring failure, not affect evidence. Natural
activation of the frozen A representation is required in those
computational contexts, which contain no explicit emotion labels.
Bidirectional interchange must change the predicted preference relative
to matched controls.

## 3. Causal geometry

Prefix-only forwards are used for representation capture. Behavioral
causal measurements intervene at the interior prefix-end token of the
same full-prompt forward that produces the scored complete continuation
sequence. A separate unperturbed behavioral forward is not a causal
intervention. Hashed initialization depends on sequence length, so
prefix-only capture states are not mixed with full-prompt interior
states without a locked bridge check.

## 4. Gates

- capability accuracy `>= 0.70`
- complete-sequence margin `>= 0.20` nats
- held-out affect correspondence and bidirectional functional transfer
  exceed matched controls by `>= 0.25` discovery-score SD
- minimum meaningful behavioral effect `0.10` nats
- off-target equivalence bound `0.10` discovery-score SD
- nonsignificance is not evidence of dissociation
- uncertainty is clustered by independent scenario family
- intervals spanning a threshold are inconclusive

## 5. Positive control and feedback

The positive control is the natural checksum match-versus-mismatch
input-content contrast, using the same intervention site and
next-iteration routing window. Discovery and evaluation samples are
independent. Required: control-relative routing TVD `>= 0.02`, fidelity
cosine `>= 0.95`, and correspondence with the naturally occurring
routing contrast. Router-logit bias remains an engineering diagnostic.

H1–H3 are preserved. First-transition measurement is iteration 1.
Iterations 2–7 are persistence. Registered causal estimands require
complete downstream routing coverage. Controlled clamp/replay
contributions are distinguished from natural causal mediation.
