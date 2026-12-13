# Modal execution infrastructure

T003 defines a local, cost-controlled Modal layout. **T005-A** adds Huginn integration job stubs in `huginn_integration.py` (CPU-first download+verify, then H100 smoke). **Remote execution is not authorized in T005-A.** Do not run `modal run`, `modal deploy`, build the heavyweight image, or create volumes until a later authorized task (T005-B + separate image/volume approvals).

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

## Approvals (F01)

Remote submission requires a row in `configs/authorizations.toml` for the **task_id and run_id**. The production file is empty (T003-R1 budget remains $0). Caller-supplied budgets cannot exceed the recorded approval. Each run ID may be used once (local ledger under `results/budget_ledger.json`). Expired and unknown identifiers are rejected.

Approvals are **per experiment**. Larger budgets, longer runtimes, more memory, different GPU types (from the published price list), and additional CPU/storage/network may be granted by adding a row. They are not hardcoded as a permanent ceiling.

Application-level safeguards **do not replace** Modal workspace spend limits, invoices, or cancellation in the Modal dashboard.

## Resource configuration

Defaults come from `configs/compute.toml`. `modal_jobs/app.py` builds function kwargs from that spec so the application and policy cannot drift.

| Setting | Value |
| --- | --- |
| Default compute | CPU-only |
| Pilot GPU candidate | 1× H100 (planning only; not enabled until explicitly authorized; H200 fallback priced) |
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

Supported launch paths (`submit_smoke_test`, `guarded_remote`) call `validate_preflight` and consume the run authorization **before** entering a remote call. Default authorized budget is **$0** (fail closed). Unbudgeted storage and network usage are prohibited unless the approval envelope includes them. Startup overhead in estimates is `max(configured overhead, startup timeout, 60s)`.

```bash
python -m routerinterp.execution.dry_run
python -m routerinterp.execution.t005_dry_run
```

Dry-run prints estimated CPU, memory, GPU (if any), startup overhead, scaledown window, and storage. It does not import a live Modal client session or create resources. The T005 dry-run prints the proposed download + H100 envelopes and remains blocked while `configs/authorizations.toml` is empty.

Application estimates are **safeguards**, not billing caps. Modal bills actual usage (including load time and scaledown). Plan included credits (Starter ~$30/month compute) are **not** authorization.

### Workspace budget controls

- Set a workspace spend limit in the Modal dashboard.
- Team/Enterprise environment-level budgets are a platform control; this repo still requires local preflight.
- Cancel: stop Apps in the dashboard or `modal app stop` **only when a later authorized task permits remote use**. T003 forbids starting apps.
- Reconcile invoices against run manifests (`estimated_cost_usd` vs `measured_cost_usd`).

Pricing used in estimates: https://modal.com/pricing retrieved **2026-12-13**.

- CPU $0.0000131 / core / sec
- Memory $0.00000222 / GiB / sec
- H100 $0.001192 / sec; H200 $0.001386 / sec; L4 $0.000206 / sec (see `configs/compute.toml`)
- Volumes $0.09 / GiB / month (1 TiB/month free on the published page; unused here)

## Volumes (not created in T003)

Intended later use:

- `routerinterp-models` — cache frozen checkpoints (never commit weights).
- `routerinterp-artifacts` — activations, logs, figures for a run.

Do not call `Volume.from_name(..., create_if_missing=True)` until an authorized later task.

## Provenance and independent review

Each future run writes a `RunManifest` (`src/routerinterp/execution/provenance.py`).

Stages: `pre_execution`, `completed`, `analysis_ready`. Git SHAs must be 40-character hex when present. Configuration hashes must match contents. Timestamps must be ISO-8601 and ordered. Artifact paths need matching SHA-256 hashes. Analysis-ready requires at least one result artifact, an immutable model revision (full commit SHA or cryptographic content hash), and meaningfully populated seeds/dependencies/intervention metadata. Execution log path and hash are required after execution. Pending measured cost is allowed on `completed` manifests for billing reconciliation and is **not** analysis-ready. Incomplete experimental manifests cannot be classified as analysis-ready.

For review:

1. Store the checksummed JSON manifest under `results/` (gitignored) and a compact summary plus SHA in `research_log/` and GitHub.
2. Record artifact hashes in the manifest so auditors can verify objects that remain on Modal volumes or local disks.

## Limitations

- Preflight cannot cap Modal’s own billing; a hung container could theoretically exceed the estimate if platform limits fail.
- Container crash rescheduling is a platform behavior and may not be fully disabled by `retries=0`.
- Importing `modal_jobs.app` constructs an `App` object locally; that is not a deploy.
- Region multipliers and non-preemptible (3×) rates are not applied unless later authorized and added to `compute.toml`.
- Estimates multiply billable time by `max_containers * (1 + retries)`.
- Application resource checks use `CONSTRUCTED_SPEC` captured at import, not a later reload of `compute.toml`.
- Local ledger locking uses `fcntl` on one machine; it is not a distributed lock.
- Modal application lifecycle (image build, registration, scale-to-zero, crash reschedule) is **deferred** until the first authorized remote execution.
