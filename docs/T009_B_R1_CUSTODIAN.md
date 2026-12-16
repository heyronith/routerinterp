# Sealed test annotation custodian workflow

The custodian is independent of model-development scoring.

## Access

- Model-development CLI: `python -m routerinterp.datasets.annotation_cli`
  - May import and score development ratings only.
  - Refuses test import and test scoring.
- Custodian CLI: `python -m routerinterp.datasets.annotation_custodian`
  - Requires `ROUTERINTERP_ANNOTATION_CUSTODIAN=1`.
  - Imports and scores sealed test ratings.
  - Writes ratings and scores only under `data/prepared/annotation/custodian/`.

## Isolation

- Test packets and source keys stay in `data/prepared/annotation/test_sealed/`.
- Distribution packets contain development items only.
- Custodian scores are not written to `execution_records/` used for model-development decisions.
- Test annotation results remain inaccessible to model-development decisions.

This workflow does not collect ratings, authorize paid annotation, or unseal primary test narratives for model development.
