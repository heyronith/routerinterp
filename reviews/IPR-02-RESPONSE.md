# IPR-02 research-lead response

**Reviewed commit:** `c5124cdb34362a384a0423d37b63ec4e7c72d207`  
**External report file:** `reviews/IPR-02.md` (verbatim source **not supplied** at T009-A or T009-A-R1; placeholder preserved)  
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
cannot be copied until the verbatim report is filed. The T009-A and T009-A-R1
authorizations bind the following items now:

| ID | Binding action | Deadline / gate | Severity / acceptance from external report |
| --- | --- | --- | --- |
| P2-F1 | Mandatory gate before scientific intervention execution | Before scientific interventions | Unfiled pending verbatim IPR-02 |
| P2-F2 | Mandatory gate before scientific intervention execution | Before scientific interventions | Unfiled pending verbatim IPR-02 |
| P2-F3 | Correct `cpu_fixture_executed` and `pretrained_t008_validation_executed` in producing code; preserve historical artifacts; append correction record | T009-A-R1 | Unfiled pending verbatim IPR-02; fields identified by the R1 authorization |
| P2-F4 | Register when verbatim review is filed | As specified in the external report | Unfiled pending verbatim IPR-02 |
| P2-F5 | Register when verbatim review is filed | As specified in the external report | Unfiled pending verbatim IPR-02 |
| P2-F6 | Register when verbatim review is filed | As specified in the external report | Unfiled pending verbatim IPR-02 |
| P2-F7 | Register when verbatim review is filed | As specified in the external report | Unfiled pending verbatim IPR-02 |

P2-F4–F7 remain **open pending verbatim source text**. They are named here so
the register is complete as IDs; invented severities, deadlines, and acceptance
criteria are not used.

## Documentation bound by T009-A

- Route-mediated effects refer to **recurrent-core routing**.
- The deterministic numerical floor is **not** a scientific null distribution.
- Locked Path-C runtime and batch-size-one policy are preserved.

## P2-F3 correction

T009-A recorded a metadata guess in `execution_records/t008_b/P2_F3_CORRECTION.json`.
T009-A-R1 corrects the reviewer-identified fields:

- `cpu_fixture_executed`
- `pretrained_t008_validation_executed`

Producing code derives those flags from verified execution context. Historical
`execution_records/t008_b/*.json` bytes are preserved. R1 correction record:
`execution_records/t008_b/P2_F3_CORRECTION_R1.json`.

## Gate

**CLEARED** for phase progression under the research-lead T009-A authorization.
T009-A itself still requires independent research-lead audit. No T010, GPU
execution, or scientific interventions are authorized by this clearance record.
