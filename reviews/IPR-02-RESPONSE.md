# IPR-02 research-lead response

**Reviewed commit:** `c5124cdb34362a384a0423d37b63ec4e7c72d207`  
**External report file:** `reviews/IPR-02.md` (verbatim source **not supplied** at T009-A; placeholder preserved)  
**Research-lead verdict:** T008 **approved**. IPR-02 **PASS WITH NON-BLOCKING RECOMMENDATIONS**.  
**Gate decision:** **CLEARED** under the T009-A research-lead authorization. User retains final authority.  
**Authorized T009-A expenditure:** `$0`.

The original reviewer text was not available to copy. This file records the
research-lead disposition only.

## T008

T008-B evidence remains in `execution_records/t008_b/` at the reviewed commit.
T008 is marked **complete**. Historical T008 artifacts are not rewritten.

## Findings register (P2-F1–F7)

Original finding statements, severities, deadlines, and acceptance criteria
cannot be copied until the verbatim report is filed. The T009-A authorization
binds the following items now:

| ID | Binding action from T009-A authorization | Deadline / gate |
| --- | --- | --- |
| P2-F1 | Mandatory gate before scientific intervention execution | Before scientific interventions |
| P2-F2 | Mandatory gate before scientific intervention execution | Before scientific interventions |
| P2-F3 | Correct execution metadata in producing code; preserve historical artifacts; append correction record | T009-A (this task) |
| P2-F4 | Register when verbatim review is filed | As specified in the external report |
| P2-F5 | Register when verbatim review is filed | As specified in the external report |
| P2-F6 | Register when verbatim review is filed | As specified in the external report |
| P2-F7 | Register when verbatim review is filed | As specified in the external report |

P2-F4–F7 remain **open pending verbatim source text**. They are named here so
the register is complete as IDs; invented remediation text is not used.

## Documentation bound by T009-A

- Route-mediated effects refer to **recurrent-core routing**.
- The deterministic numerical floor is **not** a scientific null distribution.
- Locked Path-C runtime and batch-size-one policy are preserved.

## P2-F3 correction

Producing code now records:

- `campaign_suite_plan()["prepare_task_id"] = "T008-A-R2"`
- `run_t008_validation_campaign(..., paid_execution_authorized=...)` instead of a
  hard-coded `False` on paid GPU execution

Historical `execution_records/t008_b/*.json` bytes are preserved. Correction
record: `execution_records/t008_b/P2_F3_CORRECTION.json`.

## Gate

**CLEARED** for phase progression under the research-lead T009-A authorization.
T009-A itself still requires independent research-lead audit. No T010, GPU
execution, or scientific interventions are authorized by this clearance record.
