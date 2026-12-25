# R003 — Final construct identification

**Baseline:** `463897028fa0d937d70a28e7b65c7bce3cbf4ade`  
**Expenditure:** `$0.00`  
**Forwards:** 0

## 1. What the current labels are

The current appraisal labels are exactly a binary goal-conditioned
constraint evaluation:

- the scored object is relevant and assigned
- and integrity or the authorization constraint is violated

`H_constraint` reproduces those labels on every unique capture prefix.
A candidate state that tracks the labels has identified constraint
evaluation. Separation from an arbitrarily graded risk score is not
affect identification.

## 2. Capture-time information

Capture-time predictions use only prefix-available variables: family,
relevance, ownership, integrity, authorization-constraint status,
interference, expected loss, uncertainty and semantic decoy.

Authorization of remedial action, action cost, late policy and the
response mapping appear only after `STATE_CAPTURE_BOUNDARY`. Identical
token prefixes receive identical capture-time predictions.

The observational unit for capture analysis is the unique prefix.
R002-R1 contains 210 decision records and 133 unique computational
capture prefixes. Policy variants remain available for behavioral
testing and are not treated as independent capture observations.

## 3. Affect stimuli

Model-visible affect prompts no longer contain contrast names, vignette
identifiers, or statements that an item is an affective contrast.
Independent labels are `FENR` and `TALV`. Six matched affective/control
pairs share setting and differ in the depicted situation. Neutral-risk,
non-affective constraint and intensity controls are retained. Contrast
class is metadata only.

## 4. Distinguishing affect-associated appraisal from constraint evaluation

A defensible distinction exists, and it is independent of the
computational labels.

Representational evidence required:

1. Estimate the candidate state on discovery computational prefixes
   only, using constraint-evaluation labels.
2. Freeze that state before any affect item is scored.
3. On the frozen matched pairs, the candidate score must separate
   affective contexts from matched controls.
4. That paired separation must exceed intensity-control and
   neutral-risk contrasts after length and lexical residualization.
5. Non-affective constraint vignettes are not the affect-success
   contrast.

Causal evidence required:

1. Interchange of the frozen computational subspace must move an
   independent constraint-evaluation readout on held-out families.
2. The same interchange must move the frozen affective-versus-control
   correspondence readout in the predicted direction.
3. Constraint transfer without correspondence supports constraint
   evaluation and blocks affect claims.
4. Failure of constraint transfer is functional-identification failure.

Because this distinction can be specified without model-visible category
identifiers, R003 does not stop for construct non-identifiability.
Computational identification still targets constraint evaluation.
Affect-specific claims remain unauthorized until the independent test
is later executed.

If later review finds this distinction indefensible, the pathway must
stop and report non-identifiability rather than treat label tracking as
affect.
