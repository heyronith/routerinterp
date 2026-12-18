# T011-R2 — Session reproducibility and scientific feasibility plan

**Baseline:** `861361f580a73dcd783565791253840c09eb0713`
**Planning commit bind:** `861361f580a73dcd783565791253840c09eb0713` (dirty)

Budget `$0`. Planning and local auditing only. No GPU execution, permutation reruns, sealed-test access, or T012.

## Minimal paired design (pilot)

- Topics: `15` shared discovery topics
- Records: `120` ({'desperation': 30, 'relaxation': 30, 'calmness': 30, 'frustration': 30})
- Re-extract identical texts under two new controlled independent sessions (A/B); preserve all existing scientific evidence.

## Metrics

- Activation: paired cosine / L2 by iteration
- Direction: session-A↔B cosine; cosine to frozen T011-R1 EOC
- Projection: Spearman/Pearson onto frozen T011-R1 EOC directions
- Session confound: balanced session probe on paired set

## Acceptance criteria

Frozen in `metrics_and_acceptance_criteria.json` before any execution. T011-R1 feasibility thresholds are unchanged.

## Lexical residualization audit

- T011-R1 primary nested path indirect dependency: `False`
- T011-R1 addendum path indirect dependency: `True`

## Pilot expenditure estimate (not authorized)

- GPU extractions: `240`
- Estimated wall minutes: `6.67`
- Estimated measured USD: `0.2876`
- Conservative planning ceiling USD: `1.6882`

Stop for independent review. Do not start T012.
