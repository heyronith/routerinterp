# T008-B — Pretrained Instrumentation Validation

**Baseline:** `593afcac761d66f07a5dd2789b9759a6223d8f30`  
**Authorization:** Research-lead APPROVED. Combined ceiling **$8**.

Executed the committed T008-A-R2 campaign without changing preregistered parameters or acceptance criteria.

## Runs

| Stage | App | Git SHA | Termination |
| --- | --- | --- | --- |
| CPU preflight | `ap-VYgQyYMm4tiQn2nQqDWiza` | `ae08789f214ca3752ca4e7066d8e0d989071af8c` | STOPPED verified |
| L40S Path-C | `ap-hTY7REq7GhngXzYRSvp0A2` | `d28bbe98cba44542114886b964028ca04dfcfb46` | STOPPED verified |

## Gates

- Catalog SHA-256 `054f062c…` verified before scoring.
- Coverage 32/32 (8 per bin). Five stability repeats per prompt.
- Identity exact-zero 32/32. Observed-floor clustered comparison 32/32.
- Positive control expert 0 / +5 passed; zero-bias negative control passed.
- Prefix-cache 24/24 exact comparisons.
- Peak GPU memory ≈ 17.18 GiB (hooked).

## Expenditure

Ledger consumed `$3.0475504` (authorization estimates). Modal billed `$0.34038923`. Both within `$8`.

Evidence: `execution_records/t008_b/`. Stop for research-lead audit. No T009.
