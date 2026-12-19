# T011-R2-D-R2 — CPU analysis attempt 1 (startup failure)

- Launch commit: `13ba914c678f029b556b316a31294807bbb82ce9`
- App: `ap-tCVxIGt0XEBGrO7SS76tQz` (stopped)
- Function call: `fc-01MA6ETMK2KQC54ZRQE9PMQ3DR`
- Failure: remote worker `ModuleNotFoundError: No module named 'torch'`
  (import chain via `routerinterp.representations.__init__` → fidelity → torch)
- Measured Modal billing for this `app_id`: **$0.000352** (source `modal_billing_unique_object_id_hourly_recent`; no caller-supplied substitute)
- Reservation `T011-R2-D-R2-cpu-analysis` released so a corrected image can relaunch
  within the same owner-approved $2.50 envelope
- Correction: pin CPU `torch==2.6.0` on the analysis Modal image (same as T011-R1)

No scientific interpretation. Not a successful analysis run.
