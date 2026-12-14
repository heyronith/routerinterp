# T005-B-R4-A-R1 — Final Preflight

| Field | Value |
| --- | --- |
| Status | **Preflight complete — awaiting final execution clearance** |
| Conditionally accepted baseline | `9ca0f938e806f2ad5e1f63a7c79f5222b56d3cc6` |
| Remote compile | **Not started** |
| Authorization consumption | **None** (rows prepared only) |

## 1. Modal 1.7.0 cancellation interfaces (verified)

Installed SDK `modal==1.7.0` exposes:

| Interface | Signature / command |
| --- | --- |
| `App.stop` | `stop(*, client: Client \| None = None) -> None` |
| `App.info` | `info(refresh: bool = False) -> AppInfo` |
| `App.lookup` | `lookup(name_or_app_id, *, create_if_missing=False, ...)` — `ap-...` looks up that **exact** App (ephemeral / stopped OK) |
| CLI stop | `modal app stop -y <app_id>` |
| CLI info | `modal app info --json <app_id>` |

Success requires: captured `app_id`, terminal state (`STOPPED`/`DISABLED`), and **evidence `app_id` equality** with the cancelled App.

## 2. Timeout before `app_id` capture

If the aggregate watchdog fires while `app.run()` initialization blocks **before** `app.app_id` is available:

- In-process cancel **fails closed** (`pre_app_id_timeout=True`).
- Never reports cancellation success without an exact `app_id`.
- Operator obtains the ephemeral id via `modal app list --json` (name `routerinterp-huginn-gpu`) then uses the CLI fallback.

## 3. Independent CLI cancellation fallback

```bash
modal app stop -y <app_id>
modal app info --json <app_id>
```

Or via the repo entrypoint (contacts Modal; for emergency stop only):

```bash
python -m routerinterp.execution.t005b_ops cancel-app --app-id <app_id>
```

Termination evidence must report the **same** `<app_id>`.

## 4. Billing / ongoing storage reconciliation

Rates from `configs/compute.toml` (Modal pricing page, retrieved 2026-12-13):

| Item | Value |
| --- | ---: |
| CPU | $0.0000131 / core-sec |
| Memory | $0.00000222 / GiB-sec |
| Volume storage | $0.09 / GiB-month |
| Checkpoint ~17 GiB | **~$1.53 / month** ongoing |
| Artifacts planning 5 GiB | **~$0.45 / month** ongoing |
| Combined ongoing storage | **~$1.98 / month** (~$0.066 / day) |
| Ledger consumed (preserved) | **$8.7968414** |
| R3 holdback | **$0.4766896** |
| Smoke reserve (untouched) | **$4.00** |

Prior $15 campaign: recovery **does not fit**. Prepared $18 campaign: recovery **fits** after holdback + smoke.

## 5. Prepared authorizations (not consumed)

| run_id | max_budget_usd |
| --- | ---: |
| `T005-B-total` | **18.00** (revised campaign) |
| `T005-B-image-build-R4` | **4.25055** (single recovery) |
| `T005-B-gpu-smoke` | **4.00** (preserved) |

## 6. Exact proposed execution command

```bash
python -m routerinterp.execution.t005b_ops image-build --which gpu --run-id T005-B-image-build-R4
```

Do **not** run until explicit execution clearance.

## Stop

Ready for final execution clearance. No remote compilation and no ledger consumption performed in this preflight.
