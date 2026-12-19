# T012-D-R2 — Integrated Calibration and Analysis Closeout

- Baseline: `2eb9cb9c1d148ab6ac19bc6a9665fa510c5205b2`
- Implementation SHA (gates): `85825eb122f26f65f644b03c7ec0b597f783178c`
- Auth-on SHA: `7ca13b532a8dd6be57018f21318131d4a7b9e63d`
- Execution SHA: `cdd9169ceb1776cd52dbe2094a7d0e796deeab86`
- CI at execution SHA: https://github.com/heyronith/routerinterp/actions/runs/50534729602 (success)
- Modal calibration app: `ap-nfm6nSfjAauF58PikV2bdl` / FC `fc-01MA7ZD5JX15S1W849MB8TJ6SK`
- Calibration outcome: **FAILED** — Modal function timeout 7200s (no acceptance artifact)
- Genuine analysis: **not run** (acceptance gate)
- Measured spend: **$1.051341** (calibration only; analysis $0)
- Envelope: $7 combined; within envelope: yes
- Verified termination: STOPPED at 2026-12-19 22:21:53 UTC
- Auth flags: restored to False after closeout; GPU never authorized
- Amendment `T012-D-STAT-01` / exploratory boundaries: preserved
- No retries, no methodology redesign, no GPU re-extraction
- Stop for independent scientific audit (no T013 / no IPR-03)

## Unresolved findings

1. `modal_full` calibration did not complete within 7200s; acceptance never produced.
2. Local monitor raised `FunctionTimeoutError` and exited without writing monitor artifacts (archived post-hoc).
3. Genuine CPU analysis blocked by calibration acceptance gate.

## Evidence

- `calibration_launch.json`, `calibration_monitor.json`, `execution_result.json`
- `calibration_failure/FAILURE.md`, `calibration_failure/failure.json`
- `modal_cpu_calibration/launch_state.json`
