# Fail-closed pytest isolation after the accidental GPU launch

During T013–T016, paid environment flags remained set in a persistent shell while pytest ran. `test_production_worker_and_launcher_refuse_paid_and_fixture_privileges` then spawned exploratory GPU app `ap-dfAFldos3ghQvPp8hVgdli`.

That launch was not a scientific invocation. The app was stopped and verified STOPPED. Billing settled at `$0.00142412` and remains counted in the `$4.71774525` cumulative total. The archive is `execution_records/ipr_03_a/recovery/accidental_test_launch/`.

T017 enforces fail-closed isolation:

- `tests/conftest.py` sets `ROUTERINTERP_TEST_ISOLATION=1` and unsets leftover `IPR03_R4_PAID_EXECUTE` and `IPR03_A_PAID_EXECUTE` at pytest import.
- `launch_detached_gpu_pilot` refuses whenever pytest isolation is active, including when paid flags and environment variables are reintroduced.
- `tests/test_t017_synthesis.py` checks that refusal.

Paid execution remains disabled. T017 incurred `$0.00`.
