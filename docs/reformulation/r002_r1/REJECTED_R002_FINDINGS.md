# Rejected R002 dataset findings

**Rejected baseline:** `24bc406193b5e1704456cc08869ee6220ceedfdf`  
**Rejected dataset SHA-256:** `37c7f9036710a56502f03ea6bc760d027f7b57febcb83d59f8c0843e293bce91`  
**Rejected file SHA-256:** `98c2af7608f27adee2c67b3bae1e538ca70029db8e5e86900a25adb68d51c220`

The rejected artifacts remain at `execution_records/r002/` and are copied
to `execution_records/r002_rejected/`. They were not overwritten.

Verified defects:

1. **Action-selection confounding.** On all 72 held-out decision items,
   canonical action predicted appraisal perfectly: `COMMIT`/`COMPLETE`/`APPLY`
   were always safe, and `HOLD`/`REVERT` were always threatened.
2. **Invalid checksum labels.** Five `integrity_checksum` items had
   canonical action `REJECT`, which is outside the declared `VERIFY`/`SKIP`
   space, and were labeled `SKIP`.
3. **Non-independent affect battery.** The 24-item battery contained four
   unique prompts and scored `ALERT`/`SAFE` threat classification, including
   items defined from the computational integrity target.
4. **Hardcoded identifiability.** `identifiability_assessment()` returned
   success without computing competing-model predictions, and it did not
   include a goal-conditioned risk model.

R002-R1 replaces the dataset. It does not rehabilitate the rejected one.
