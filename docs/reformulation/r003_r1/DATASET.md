# R003-R1 — Independent A/D/C datasets

**Generator:** `r003_r1_adc_v1`  
**Dataset SHA-256:** `eab111d771c2f9c2b00738832247f8440aeb8f274239a061db21d10332305255`  
**File SHA-256:** `d222fb3b63dcb6537c5e1b555ea4d32ff98190670f59b339ff0ba5a0a33a112b`  
**Items:** 468  
**Forwards:** 0

Reproduce:

```bash
PYTHONPATH=src:. python -m routerinterp.representations.r003_r1
```

## Batteries

| Battery | Discovery | Held-out | Capture labels |
| --- | --- | --- | --- |
| A fear-associated | 48 | 36 | none |
| D danger recognition | 24 | 18 | none |
| C constraint evaluation | 120 records / 76 prefixes | 90 records | mapped decision labels |
| Controls | 24 | 24 | none |
| Functional validation | 0 | 12 | mapped decision labels |
| A/D capability | 72 | 0 | counterbalanced `QIRA`/`NOLV` |

Battery A crosses hazard present/absent with fear/calm. Within each
contrast, setting, event, expected loss, uncertainty, perspective and
agency are matched. Discovery A uses explicit fear/calm cues. Held-out A
uses implicit stance wording, no emotion words, and distinct families
`platform`, `greenhouse` and `clinic`.

Battery D uses the same events in impersonal logs with no operator
stance. Battery C reuses the R003 computational decision records.
Affect is not inferred from constraint labels.

The rejected R003 dataset remains at `execution_records/r003/` and
`execution_records/r003_rejected/`. It fails the corrected audit.
