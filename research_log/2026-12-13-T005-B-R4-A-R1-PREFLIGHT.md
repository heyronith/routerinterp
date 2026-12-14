# Research log — T005-B-R4-A-R1 final preflight

- Date: 2026-12-13
- Baseline: conditionally accepted `9ca0f938e806f2ad5e1f63a7c79f5222b56d3cc6`
- Verified Modal 1.7.0 `App.stop` / `App.info` / `App.lookup(ap-…)` cancel surface; pre-`app_id` fail-closed path; CLI `modal app stop -y` + `info --json` with exact-id evidence.
- Billing/storage recon: compute.toml rates; checkpoint ~17 GiB ≈ $1.53/mo ongoing.
- Prepared auths: campaign $18; recovery `T005-B-image-build-R4` $4.25055; smoke $4 untouched.
- Proposed command: `python -m routerinterp.execution.t005b_ops image-build --which gpu --run-id T005-B-image-build-R4`
- No remote compile; no auth consumption. Awaiting execution clearance.
