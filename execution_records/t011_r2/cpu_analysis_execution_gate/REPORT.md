# T011-R2-D-R2 — Execution Gate Amendment

- Baseline: `6c72d9ea917b4e4995aad8611dc853c80eccbd7a`
- `CPU_ANALYSIS_AUTHORIZED`: False (until CI verification of this amendment)
- Budget for corrections: **$0**
- Subsequent CPU envelope: **$2.50** (owner-approved; not spent in this amendment)

## Defects corrected

1. Removed empty `AUTH_PROPAGATION_ENV` Modal injection; worker binds verified token.
   Production worker env tested exactly (`CPU_ANALYSIS_EXECUTE` + remote layout; no empty AUTH).
2. Expenditure refresh before reservation; post-termination measured billing is
   app-specific unique `object_id` spend only (no caller-supplied USD estimate).
3. Detached `app_id` / `function_call_id` persisted immediately; monitor/retrieve
   resume from launch state without relaunch.
4. Acceptance requires genuine payload, dual SHAs (extraction ≠ analysis),
   `N_BOOTSTRAP=2000`, and retrieved `analyze.json` hash match to stage seal.

## Verification

Mocked Modal + billing path: `tests/test_t011_r2_d_r2_remote_integration.py`

## Stop

After CI green on this amendment, one authorized detached Modal CPU analysis run
may proceed within the $2.50 envelope. No T012 / no scientific interpretation here.
