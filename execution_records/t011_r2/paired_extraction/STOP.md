# T011-R2-B — Budget reconciliation amendment (gates cleared)

## Prior stop (superseded for spend basis)

At `a124c74`, launch stopped because `ledger_already_spent_usd()` (~$27.92 authorization envelopes) + envelope exceeded $30. That helper is **not** the research-lead spend basis. See `budget_gate_stop.json` (retained) and `ACCOUNTING_CORRECTIONS.md`.

## Research-lead amendment applied

- **$30** = current cumulative T011-phase execution ceiling (not lifetime).
- **$15** = cumulative T011-R2 expenditure only.
- Spend = unique Modal `object_id` billing (+ outstanding reservations), not summed envelopes.
- Original ledger preserved: `ledger_original_preserved.json`.

## Dual gates (pre-authorization)

| Gate | Already spent | + envelope $3.4455992 | Ceiling | Result |
|------|---------------|------------------------|---------|--------|
| T011-R2 | $0.00 (unique T011-R2 billing) | $3.4455992 | $15 | PASS |
| Project current | $12.191959 (unique T011-family) | $15.6375582 | $30 | PASS |

Source: `budget_reconciliation.json` (`uncertain: false`).

## Review archive

- IER-01-R1 archived at `22b71e0` (APPROVE WITH CONDITIONS).
- Controlled path: preflight → launch → monitor → retrieve only.
- Analyze / closeout / T012 remain blocked.
