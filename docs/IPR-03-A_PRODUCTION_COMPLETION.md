# T013–T016 — Production completion

**Status:** Implementation complete pending audit. Scientific execution unexecuted.  
**Baseline:** `3a590db9e12c4608f1ae5e1e54e2d17246699ac6`  
**Paid execution:** unauthorized. `$4` is a planning ceiling only.

This package completes the existing exploratory pilot. It reuses the locked sample, dose, directions, clamp window, readout iteration and control families. It does not launch GPU work, open the sealed test partition, or make confirmatory claims.

## Production pathway

- `modal_jobs.ipr03_a_gpu.launch_detached_gpu_pilot` packages the pinned Path-C image and runtime files, then spawns a detached L40S function with an 1,800 s timeout.
- `run_path_c_worker` loads `load_verified_path_c_engineering_model`, authenticates the 24 validation texts from the launch payload, and scores the iteration-2 T011 probe.
- `launch_pilot_campaign` reserves ledgers, persists app identity, polls, commits and retrieves the volume, settles billing, and refuses automatic relaunch.
- Paid flags remain closed, so an authorized-looking launch still fails closed.

## Scientific corrections

- H2 uses the iteration-2 readout contrasts B−C and D−A versus matched controls. C−A remains secondary.
- H1 reports correspondence of treatment routing shifts with the discovery-only natural-contrast pattern.
- Family-specific H2/H3 contrasts and draw-level readout uncertainty are archived.
- Positive and negative perturbations are matched separately. GPU-realized B and C perturbations are archived from actual pre/post tensors.
- Mechanical integrity checks every declared recurrent-core clamp/replay site. Scientific replay correspondence is reported separately under preregistered criteria.

## Integrity and records

The isolated replica copies the runtime filesystem and executes direction, probe, sample and calibration loading. Historical recovery cites the relative-dose closeout: FAIL integrity, `$0.046992`, evaluation never started. The independent reviewer approved a conditional recovery; research leadership subsequently suspended it. Integration-era P2-F2 dose-0.25 cosine failure and descriptive-only P2-F1 remain preserved.

## Cost

3,696 forwards, 154 per prompt, recurrent depth 8, checkpoint overhead included. Sequential peak under the 1,800 s timeout remains inside `$4`. Concurrent reservation of all six invocations would exceed `$4`, so launches stay sequential.

## Stop

Stop for final implementation verification and owner authorization. Do not launch paid execution.
