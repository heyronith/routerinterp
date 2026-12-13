# Modal execution infrastructure

T003 defines a local, cost-controlled Modal layout. **Remote execution is not authorized.** Do not run `modal run`, `modal deploy`, or create volumes.

Pinned SDK: **modal==1.7.0** (verified 2026-12-13 against [Modal docs](https://modal.com/docs), [App SDK](https://modal.com/docs/sdk/py/latest/App), and [pricing](https://modal.com/pricing)).

## Local install

Base package and GitHub Actions do not require Modal tokens.

```bash
pip install -e ".[dev]"     # includes modal==1.7.0 for import/tests; no credentials
pip install -e ".[modal]"   # same pin, for workstations that will later authenticate
```

Authenticate **only on a local machine**, never in GitHub Actions:

```bash
python -m modal setup
# or set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in a gitignored .env
```

Select an environment with `MODAL_ENVIRONMENT` if the workspace uses named environments. Keep tokens out of Git.

## Resource configuration

From `configs/compute.toml` and `FUNCTION_KWARGS` in `app.py`:

| Setting | Value |
| --- | --- |
| Default compute | CPU-only |
| Pilot GPU candidate | 1× L4 (not enabled until explicitly authorized) |
| max_containers | 1 |
| min_containers | 0 |
| retries | 0 (no application retries) |
| schedule | none |
| public endpoints | none |
| persistent deploy | not used |
| timeout | 300 s |
| startup_timeout | 120 s |
| scaledown_window | 10 s |
| cpu | 1 physical core |
| memory | 2 GiB |

## Preflight and dry-run

All project-controlled remote entrypoints must call `guarded_remote` / `validate_preflight` before submission. Default authorized budget is **$0** (fail closed).

```bash
python -m routerinterp.execution.dry_run
```

Dry-run prints estimated CPU, memory, GPU (if any), startup overhead, scaledown window, and storage. It does not import a live Modal client session or create resources.

Application estimates are **safeguards**, not billing caps. Modal bills actual usage (including load time and scaledown). Plan included credits (Starter ~$30/month compute) are **not** authorization.

### Workspace budget controls

- Set a workspace spend limit in the Modal dashboard.
- Team/Enterprise environment-level budgets are a platform control; this repo still requires local preflight.
- Cancel: stop Apps in the dashboard or `modal app stop` **only when a later authorized task permits remote use**. T003 forbids starting apps.
- Reconcile invoices against run manifests (`estimated_cost_usd` vs `measured_cost_usd`).

Pricing used in estimates: https://modal.com/pricing retrieved **2026-12-13**.

- CPU $0.0000131 / core / sec
- Memory $0.00000222 / GiB / sec
- L4 $0.000206 / sec
- Volumes $0.09 / GiB / month (1 TiB/month free on the published page; unused here)

## Volumes (not created in T003)

Intended later use:

- `routerinterp-models` — cache frozen checkpoints (never commit weights).
- `routerinterp-artifacts` — activations, logs, figures for a run.

Do not call `Volume.from_name(..., create_if_missing=True)` until an authorized later task.

## Provenance and independent review

Each future run writes a `RunManifest` (see `src/routerinterp/execution/provenance.py`). Fields unknown before execution are `pending` or `not_applicable`.

For review:

1. Store the checksummed JSON manifest under `results/` (gitignored) and a compact summary plus SHA in `research_log/` and GitHub.
2. Record artifact hashes in the manifest so auditors can verify objects that remain on Modal volumes or local disks.

## Limitations

- Preflight cannot cap Modal’s own billing; a hung container could theoretically exceed the estimate if platform limits fail.
- Container crash rescheduling is a platform behavior and may not be fully disabled by `retries=0`.
- Importing `modal_jobs.app` constructs an `App` object locally; that is not a deploy.
- Region multipliers and non-preemptible (3×) rates are not applied unless later authorized and added to `compute.toml`.
