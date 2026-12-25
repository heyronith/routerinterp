# Expenditure and reservation reconciliation

**Task:** FINAL  
**Baseline:** `24bb94d4aadf017c55f4f0658a3ffc5a8ef85311`  
**FINAL additional expenditure:** `$0.00`  
**Modal billing query in this task:** none  

This note reconciles archived campaign figures. It does not create a new
platform-billed total.

## 1. Exploratory T013–T016 campaign

Source: `execution_records/ipr_03_a/recovery/CLOSEOUT.md`,
`closeout.json`, `billing_settlement.json` and
`continuation_stage_ledger.json`.

| Item | USD |
| --- | --- |
| Original FAIL invocation | `0.051539` |
| Accidental test launch, no scientific forwards | `0.00142412` |
| Recovery 0000 | `0.71398413` |
| Recovery 0001 | `0.814528` |
| Recovery 0002 | `0.73906` |
| Recovery 0003 | `0.729105` |
| Recovery 0004 | `0.860096` |
| Recovery 0005 | `0.808009` |
| Campaign settled total | `4.71774525` |
| Campaign ceiling | `5.50` |
| Campaign outstanding reservations | `0.0` |

The historical incomplete-recovery figure `$0.71398413` is recovery 0000
and is already inside the campaign total. It is not added again.

## 2. Reformulation and closure

| Task | Forwards | Spend |
| --- | --- | --- |
| R001 | 0 | `$0.00` |
| R002 | 0 | `$0.00` |
| R002-R1 | 0 | `$0.00` |
| R003 | 0 | `$0.00` |
| IPR-R1 | 0 | `$0.00` |
| R003-R1 | 0 | `$0.00` |
| FINAL | 0 | `$0.00` |

The reformulation pilot ceiling `$10.00` was unused. R004's `$2.00`
allocation was unused. Reformulation outstanding reservations are `$0`.

## 3. Project-ledger snapshots, kept distinct

These figures are earlier or broader ledger snapshots. They must not
replace the campaign closeout figure `$4.71774525`.

| Snapshot | Consumed | Reserved | Notes |
| --- | --- | --- | --- |
| IPR-03-R5.5 after reconciliation | `$29.73385155` later `$29.73427337` | `$0.0` | earlier project total |
| IPR-03-R5.9 after reconciliation | `$37.69384748` | `$0.0` | pre-integration remaining-campaign snapshot; omits later campaign rows |
| Recovery `project_ledger_snapshot.json` | `$45.62655155` | `$1.39259563` | includes exploratory campaign rows |

The recovery project-ledger snapshot still lists two unresolved holds
that predate the exploratory campaign:

- `IPR-03-integration-gpu_0000-later-billing-delta`: `$0.03987163`
- `IPR-03-integration-reextract_0000`: `$1.352724`

Those holds total `$1.39259563`. They are not T013–T016 campaign
reservations. Campaign closeout outstanding reservations remain `$0.0`.
This closure did not re-query Modal, so live platform status of those
historical holds is not re-measured here.

The snapshot consumed total `$45.62655155` is a ledger sum. Prior
records already noted possible T010 row duplication. That snapshot is
not treated as a newly verified platform-billed project total.

Local `results/budget_ledger.json` is gitignored. The copy present in
this worktree matches the recovery snapshot consumed and reserved
figures. It is not committed.

## 4. Closure position

- FINAL spend `$0.00`
- Reformulation spend `$0.00`
- Unused reformulation ceiling `$10.00`
- Campaign settled spend `$4.71774525`
- Campaign outstanding reservations `$0.0`
- Historical unresolved project-ledger holds `$1.39259563`, preserved
  and not released by this task
- No new reservation was created
- Paid execution remains disabled
