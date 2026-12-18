# T011-R2-B — Budget accounting corrections

**Baseline:** `a124c7483692b067ff115b68a23bd9bf45b1bdcd`  
**Record:** `budget_reconciliation.json`  
**Ledger snapshot (unmodified):** `ledger_original_preserved.json`

## Research-lead rules applied

1. The **$30** figure is the *current* cumulative execution ceiling for the T011 phase. It is **not** the lifetime project Modal budget.
2. The **$15** figure is cumulative **T011-R2** expenditure only.
3. Actual project expenditure is derived from **unique, attributable Modal billing records** keyed by `object_id` (app ID), not from summed authorization envelopes in `results/budget_ledger.json`.

## Why the prior gate stop was incorrect as a spend basis

At `a124c74`, launch was stopped because `ledger_already_spent_usd()` summed **all** consumed authorization envelopes (~$27.92). Adding the paired-session envelope (~$3.45) exceeded $30.

That helper mixes:

- T010 smoke/full authorization envelopes (planning ceilings consumed at launch, not unique billed T011-phase spend), and
- the T011-R1 Modal CPU consume, which already equals the unique T011-R1 billing total ($12.191959).

Summing envelopes therefore **double-counts relative to a billing-based T011 current ceiling** and is not the research-lead spend basis.

## Corrections (attributable; ledger preserved)

| Item | Prior (incorrect for dual gates) | Corrected basis |
|------|----------------------------------|-----------------|
| T011-R2 already spent | Implicitly treated as project ledger sum ($27.92) if naïve helper reused | Unique billing with T011-R2 description markers: **$0.00** |
| Project ($30) already spent | Sum of all ledger `consumed` envelopes: **$27.9204842** | Unique T011-family billing (`t011-r1` / `t011-r2` markers): **$12.191959** |
| Envelope for this launch | $3.4455992 (unchanged) | $3.4455992 |
| Outstanding reservations | none | included when present (`reserved` with `T011` / `T011-R2` prefixes) |
| All-workspace unique total | n/a | **$34.791105** informational only; **not** the $30 gate |

## Dual gates after correction (pre-launch)

- T011-R2 $15: $0.00 + $3.4455992 = **$3.4455992 ≤ $15** — pass
- Project $30: $12.191959 + $3.4455992 = **$15.6375582 ≤ $30** — pass
- Reconciliation `uncertain`: **false** (both workspace billing fetches OK)

## Non-corrections

- `results/budget_ledger.json` was **not** reset, deleted, or rewritten for this amendment.
- Historical T010 / T011-R1 consumed rows remain as authorization provenance.
- Prior stop artifacts (`STOP.md`, `budget_gate_stop.json`) are retained as evidence of the incorrect envelope-sum reading.
