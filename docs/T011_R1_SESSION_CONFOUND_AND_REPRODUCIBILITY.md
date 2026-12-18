# T011-R1 — Extraction-session confound and reproducibility check

## Remaining confound

T010-B recovery versus T010-B-R1 resume extraction is category-collinear for the
primary constructs:

- Desperation records are entirely from the recovered T010-B session.
- Relaxation and primary-neutral records are entirely from the resume-extracted
  T010-B-R1 session.
- Frustration is the only affective category present in both sessions.

All-primary session-probe AUROC is therefore confounded with category (original
T011 value ≈ `0.9631`). Within-frustration session decoding remains near chance
(≈ `0.5564`) and is the only within-category session comparison available in
discovery.

T011-R1 corrected nested statistics for desperation, relaxation, and
relaxation-versus-calmness. It does **not** remove the extraction-session
confound for primary constructs. Session labels still mark recovery versus
resume provenance; primary-construct session effects cannot be identified
separately from category in this discovery pool.

## Why this matters before causal interventions

Intervention and dose-calibration work that treats primary relaxation or
desperation directions as construct-pure may partly track session/provenance
structure. Discriminant relaxation-versus-calmness is within the
resume-extracted session for both classes and is less exposed to the recovery
versus resume split, but it does not certify that primary directions are
session-free.

## Proposed balanced reproducibility check (pre-causal)

Before T013+ causal interventions, run a **balanced session-held-out
reproducibility check** on discovery (still sealed-test closed):

1. **Scope:** Frustration-only and any future dual-session categories; plus a
   synthetic balance check that downsamples categories so recovered and resume
   counts match where both exist.
2. **Train / evaluate:** Fit primary directions and probes with session-aware
   blocking or session-balanced resampling; report AUROC deltas versus the
   session-agnostic T011-R1 estimates.
3. **Decision rule (proposal, not frozen):** Proceed to causal pilots only if
   (a) within-frustration session decoding remains near chance, and
   (b) session-balanced primary estimates remain above the existing feasibility
   thresholds without threshold modification.
4. **Non-goals:** No sealed-test access; no threshold changes after inspecting
   new results; no T012 start from this check alone.

## Status

Documented as a T011-R1 addendum prerequisite note. Not executed here. No GPU
jobs, permutation reruns, or sealed-test access.
