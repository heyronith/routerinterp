# Corrected relaunch deviation (T011-R2-D-R2-RELAUNCH-01)

## Summary

One engineering failure occurred before scientific analysis produced outputs.
After an image correction and CI verification, a single owner-approved relaunch
within the same $2.50 CPU envelope succeeded. This is a documented deviation,
**not** an automatic scientific retry.

## Attempt 1 (failure)

- Launch commit: `13ba914c678f029b556b316a31294807bbb82ce9`
- App: `ap-tCVxIGt0XEBGrO7SS76tQz`
- Function call: `fc-01MA6ETMK2KQC54ZRQE9PMQ3DR`
- Failure: remote worker `ModuleNotFoundError: No module named 'torch'`
  (import via `routerinterp.representations` package init → fidelity → torch)
- Scientific outputs: **none**
- Measured spend: **$0.000352**
- Evidence: `../cpu_analysis_attempt1_torch_startup_failure/`
- Reservation for `T011-R2-D-R2-cpu-analysis` was released

## Correction (no scientific methodology change)

- Pin CPU `torch==2.6.0` on the Modal analysis image (same pattern as T011-R1)
- Keep `CPU_ANALYSIS_AUTHORIZED=False` until CI green (`d46669e` / run 50459084549)
- Re-authorize only for one detached run

## Attempt 2 (authorized success)

- Launch commit: `38897068047e0f36d1519cdb5446e1406c842689`
- App: `ap-rRozoEszhwKepVBlPBFW3J`
- Function call: `fc-01MA6JVNS295EYY3H1E5K39TP8`
- Genuine analysis with N_BOOTSTRAP=2000; unified decision pass
- Measured spend: **$0.017622**
- Evidence: `../cpu_analysis_authorized_run/`

## Post-run closeout fixes (no relaunch)

Local retrieve/hash-gate nesting, same-day hourly billing measurement, and
resume-after-disconnect monitoring were corrected after the Modal job had
already completed successfully. No second analysis launch was performed for
those fixes.
