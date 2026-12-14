# Append-only budget reconciliation (T005-P-R1)

**Status:** Design specification. No live migration writes in this task.

## 1. Principles

1. **Append-only:** never rewrite historical rows; corrections are new rows with `supersedes_row_id`.
2. Separate columns for **authorization consumed**, **platform metered**, and **platform billed**.
3. Tag every row with **workspace_id** / Modal profile name.
4. Lifetime totals = sum across workspaces; personal cash ≠ credits.
5. Credits (≤$30) reduce personal cash but still count toward the **$100** resource envelope when used.

## 2. Schema (proposed JSONL)

Path (future): `execution_records/budget/reconciliation.jsonl`

```json
{
  "row_id": "br-0007",
  "recorded_at_utc": "2026-12-14T15:00:00+00:00",
  "workspace_id": "old-workspace-name",
  "account_role": "historical|primary",
  "event": "t005b_r4_image_build",
  "run_id": "T005-B-image-build-R4",
  "git_commit": "daa7f3ee…",
  "authorization_consumed_usd": 4.25055,
  "platform_metered_usd": 0.00001152,
  "platform_billed_delta_usd": null,
  "credits_applied_usd": null,
  "personal_cash_usd": null,
  "evidence_paths": ["execution_records/t005b/SUMMARY_R4.json"],
  "notes": "Auth consumed at launch; client disconnect; FA3 not reached",
  "supersedes_row_id": null
}
```

## 3. Seed rows (to materialize when migration is authorized)

| Event | Auth USD | Platform metered / billed | Source |
| --- | ---: | --- | --- |
| T005-B volume-create | 1.8033326 | (in campaign) | ledger |
| T005-B checkpoint-download | 1.1802672 | (egress/CPU) | ledger + billing |
| T005-B image-build + R1–R3 | 4×1.4533104 | R3 ephemeral ≈1.93 billed delta | ledger + R3 summary |
| T005-B image-build-R4 | 4.25055 | ≈0.00001152 metered | SUMMARY_R4 |
| Smoke | 0 (unconsumed) | 0 | ledger |
| **Ledger total** | **13.0473914** | — | `budget_ledger.json` |
| Workspace billed after R4 | — | **5.06** snapshot | `billing_after_r4.txt` |

## 4. Lifetime roll-up formula

```
resource_used ≈ sum(platform_billed_deltas) + pending_metered
             + storage_accrual_estimate
personal_cash ≈ resource_used - credits_applied  (floored at 0)
```

Hard stops (`configs/lifetime_budget.toml`):

- personal_cash ≥ **70** → terminate paid work
- resource_used ≥ **100** → terminate
- cumulative planning ≥ **55** → warn / require research-lead re-approval

## 5. Dual-account rules

| Account | Role |
| --- | --- |
| Historical (T005-B) | Read-only for new science after cutover; recon continues |
| Primary (new) | All new authorized jobs; L40S default |

Cross-account double-counting forbidden: a single `run_id` appears once as the consuming event.
