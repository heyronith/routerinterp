# Modal workspace migration runbook (T005-P-R1; prep T005-M-R2)

**Status:** Specification / runbook + **read-only verification prep** (`routerinterp.execution.workspace_verify`). **$0**.  
**Goal:** Move scientific compute to a new Modal workspace under the lifetime budget, without losing provenance of historical T005-B spend.

**T005-M-R2 / T005-M-R3:** `verify_workspace_readonly(execute=True)` records identity, billing, credits/billed cost, and resource inventory with **credential redaction**. Default `execute=False` for CI. Never launches jobs.  
Evidence: `execution_records/migration/t005m_r3_workspace_verify.json`.  
Smoke plan (not launched): `execution_records/migration/t005m_r3_pytorch_smoke_plan.json` via `build_minimal_pytorch_modal_plan()`.

## 1. Pre-migration inventory (non-billable where possible)

| Check | Command / action | Billable? |
| --- | --- | --- |
| Current profile | `modal profile current` | No |
| Token presence | Confirm `~/.modal.toml` keys exist; **do not commit** | No |
| App list | `modal app list` | No |
| Volume list | `modal volume list` | No |
| Billing summary | `modal billing summary` | No (read) |
| Billing rates | `modal billing rates` | No |
| Named images | `modal image names list` | No |

Record outputs under `execution_records/migration/` **only in a later authorized task** (not during T005-P-R1).

## 2. Historical assets to preserve (do not delete)

| Asset | Name / ID | Note |
| --- | --- | --- |
| Checkpoint volume | `routerinterp-models` (`moe_huginn/…`) | Preserve until explicit deletion auth |
| Artifacts volume | `routerinterp-artifacts` | May be empty; preserve |
| Ledger | `results/budget_ledger.json` + `execution_records/t005b/**` | Copy hashes into append-only recon |
| R4 app evidence | `ap-w2kdvI0QCi3Xwq19B5XIwH` | Stopped; logs already archived |

**Prohibition:** volume deletion is unauthorized.

## 3. New workspace procedure (execute only when authorized)

1. Create / select new Modal workspace; apply ≤$30 credits if available.
2. `modal token new` / profile switch; store secrets locally only.
3. Verify identity: `modal profile current` shows the **new** workspace name.
4. Non-billable verification: `modal billing summary`, `modal app list`, `modal volume list`.
5. Re-create **empty** volume names only if authorized; prefer **copy** of checkpoint via authorized download/upload job — **not** in T005-P-R1.
6. Update `.env.example` variable names if workspace-specific secret names change; never commit secrets.
7. Append a reconciliation row (see `docs/BUDGET_RECONCILIATION.md`) linking old vs new workspace IDs.

## 4. Billing / credit verification checklist

- [ ] New workspace identity string recorded
- [ ] Credits balance observed (≤$30 toward lifetime $100)
- [ ] Personal payment method ceiling mentally mapped to **$70** max
- [ ] `treat_credits_as_authorization = false` still enforced in code/config
- [ ] No GPU job started during verification

## 5. Cutover rules

- Do not run new paid jobs on the **old** workspace after cutover without research-lead approval.
- Historical billed figures remain in append-only recon; do not “reset” lifetime spend to zero.
- Smoke / fidelity / causal jobs use **L40S** feasibility path unless a written exception authorizes H100.
