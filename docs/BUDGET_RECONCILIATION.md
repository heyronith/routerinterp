# Append-only budget reconciliation (T005-P-R1)

**Status:** Design specification. No live migration writes in this task.

## 1. Principles

1. **Append-only:** never rewrite historical rows; corrections are new rows with `supersedes_row_id`.
2. Separate columns for **authorization consumed**, **platform metered**, and **platform billed (gross resource)**.
3. Tag every row with **workspace_id** / Modal profile name.
4. **Gross resource** + **credits applied** + **net personal** with invariant  
   `gross = credits_applied + net_personal` (no double counting).
5. Credits (≤$30) reduce **net personal** but still count toward the **$100 project target** when used as resource.
6. **$100 is a project target.** Projected overrun requires **explicit user approval** to continue; fail-closed execution authorizations remain. Do not treat $100 as automatic project abandonment.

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
gross_resource ≈ sum(platform_billed_deltas) + pending_metered + storage_accrual
credits_applied ≤ min(30, gross_resource)   # recorded per workspace
net_personal = gross_resource - credits_applied   # ≥ 0
check: gross_resource == credits_applied + net_personal
```

Gates (`configs/lifetime_budget.toml`):

- net_personal ≥ **70** → stop paid work (personal cap)
- gross_resource ≥ **100** → **warn**; continue only with **explicit user approval**
- cumulative planning ≥ **55** → warn / research-lead re-approval
- Missing/invalid run authorization → **fail closed** (unchanged)

## 4.1 Phase allocation vs historical (T005-M)

Planning under conservative **$55** cumulative target:

| Bucket | USD |
| --- | ---: |
| Historical platform billed (R4 snapshot) | 5.06 |
| Phase 2 | 15.00 |
| Phase 3 | 7.00 |
| Phase 4 | 14.00 |
| Phase 5 | 9.00 |
| Contingency | 4.94 |
| **Sum** | **55.00** |

Ledger authorization totals (~$13.05) remain separate from gross platform billed.

## 5. Dual-account rules

| Account | Role |
| --- | --- |
| Historical (T005-B) | Read-only for new science after cutover; recon continues |
| Primary (new) | All new authorized jobs; L40S default |

Cross-account double-counting forbidden: a single `run_id` appears once as the consuming event.
