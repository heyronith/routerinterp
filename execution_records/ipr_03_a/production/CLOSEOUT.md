# IPR-03-A exploratory pilot closeout

Outcome: **FAIL**. Remote packaging integrity failure.

Execution commit: `79910f6c04d3a8325ec1c3788d51e3ff485f5101`.
CI: https://github.com/heyronith/routerinterp/actions/runs/51660027087.

Invocation `IPR-03-A-exploratory-pilot-gpu_0000` started on L40S and failed before scientific forwards.
The remote worker could not read `/root/execution_records/ipr_03_canonical_directions/artifact_seal.json`.
The local isolated replica copies whole artifact trees; the Modal image packages only `required_runtime_files`, which omitted `artifact_seal.json` and `artifact_lock.json`.

Prompts completed: 0 / 24. Forwards completed: 0 / 3696.
H1, H2 and H3 were not evaluated. No scientific measurements were archived.

Measured spend: `$0.051539` of the `$5` ceiling.
GPU termination verified: `ap-SCiYpyG1lUQcL2VGmXtnhB` STOPPED.
Invocations 0001–0005 were not started. Automatic relaunch is refused.

The local supervisor process exited after spawn; monitoring was resumed against the live function call. Invocation 0000 was not relaunched.

Sealed-test access did not occur. Confirmatory T013 was not started. IPR-03 remains uncleared.
Paid execution is disabled after closeout.

Stop for independent scientific analysis.
