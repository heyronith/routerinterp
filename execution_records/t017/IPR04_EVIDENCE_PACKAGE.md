# T017 evidence package for later IPR-04 review

**Status:** prepared for research-lead audit. IPR-04 is not started.  
**Baseline:** `e5e75f65b8c37c172dd41c7888181d6042a01d58`  
**T017 expenditure:** `$0.00`  
**IPR-03:** not cleared  
**Sealed test:** locked  
**Confirmatory protocol:** not activated  

This package consolidates authenticated exploratory evidence and the T017 synthesis. It is not an IPR-04 report. No fictional review is created.

## Required reviewer inputs

- `AGENTS.md`
- `RESEARCH_PROTOCOL.md`
- `ROADMAP.md`
- `reviews/REVIEWER_BRIEF.md`
- `reviews/README.md`
- `reviews/REVIEW_TEMPLATE.md`
- `docs/T017_SCIENTIFIC_SYNTHESIS.md`
- `docs/T017_GO_NO_GO_DECISION.md`

## Authentication and analysis

- `execution_records/t017/authentication.json`
- `execution_records/t017/sample_membership.json`
- `execution_records/t017/integrity.json`
- `execution_records/t017/registered_estimands.json`
- `execution_records/t017/retrospective_sensitivity.json`
- `execution_records/t017/prompt_level_table.json`
- `execution_records/t017/summary.json`
- `src/routerinterp/representations/t017/`

Reproduce with `PYTHONPATH=src:. python -m routerinterp.representations.t017`.

## Figures

- `execution_records/t017/figures/h1_routing_magnitude_and_controls.svg`
- `execution_records/t017/figures/h1_natural_pattern_specificity.svg`
- `execution_records/t017/figures/h1_family_absolute_tvd.svg`
- `execution_records/t017/figures/h1_topic_heterogeneity.svg`
- `execution_records/t017/figures/h2_readout_contrasts.svg`
- `execution_records/t017/figures/h3_odd_even_feedback.svg`

## Campaign evidence

- Per-invocation retrieved artifacts under `execution_records/ipr_03_a/recovery/IPR-03-A-exploratory-pilot-recovery-gpu_0000` through `_0005`
- Hash manifests: `execution_records/ipr_03_a/recovery/scientific_artifact_hashes.json` and each later invocation `scientific_artifact_hashes.json`
- Campaign closeout: `execution_records/ipr_03_a/recovery/CLOSEOUT.md`, `closeout.json`, `analysis.json`, `classification.json`
- GPU termination and settlement: `gpu_termination.json`, `billing_settlement.json`

## Historical records preserved

- Original exploratory FAIL: `execution_records/ipr_03_a/production/`
- Incomplete recovery: `execution_records/ipr_03_a/recovery/historical_incomplete/`
- Failed continuation launches: `execution_records/ipr_03_a/recovery/failed_continuation_launches/`
- Accidental test GPU launch: `execution_records/ipr_03_a/recovery/accidental_test_launch/`
- Prospective numerical FAIL and relative-dose integrity FAIL remain in their original directories

## Locks

- `PAID_EXECUTION_AUTHORIZED = False`
- `EXPLORATORY_PILOT_AUTHORIZED = False`
- `SEALED_TEST_ACCESSED = False`
- `IPR03_CLEARED = False`
- Pytest refuses `launch_detached_gpu_pilot` even if paid environment flags are set

## Claim limits

Exploratory intervals are not confirmatory tests. The recommended decision is to conclude the current experimental pathway with qualified negative findings. That recommendation is pending research-lead audit.
