# T013–T016 — Scientific campaign continuation

**Baseline:** `59fb117c68730a500182c54d0e7920b6d444d738`  
**Ceiling:** `$5.50` cumulative, including `$0.051539`, `$0.71398413` and the accidental test-launch spend `$0.00142412`.  
**Timeout:** 1,800 s. Remaining recovery invocations 0001–0005.

Owner authorization continues the registered exploratory campaign. Invocation 0000 and its 616 forwards are retained. Scientific parameters, controls, estimands and acceptance thresholds remain unchanged. Sealed-test data stay locked.

Unstable billing observations are a settlement hold. Outstanding reservations remain until repeated observations agree. Settlement rechecks are bounded and do not restart the GPU. The next invocation starts only after verified termination, artifact retrieval and budget reconciliation.

```
IPR03_R4_PAID_EXECUTE=1 IPR03_A_PAID_EXECUTE=1 \
PYTHONPATH=src:. python -m routerinterp.representations.ipr03_a.supervise
```

Descriptive interim analysis of the four completed prompts occurred before continuation and did not modify the design.

Continuation writes remaining launch payloads to `continuation_launch_payload.json` so the tracked historical payloads stay intact. Two earlier continuation launches refused a dirty tracked tree before any remaining GPU invocation started. Those refused launches are archived under `failed_continuation_launches/`.

An accidental pytest GPU launch during continuation work settled at `$0.00142412` and is archived under `accidental_test_launch/`. It is not a scientific invocation.

The GPU worker commits the Modal volume inside the container. Local `Volume.commit()` and `Volume.reload()` are refused outside a running function, so the supervisor confirms the volume exists and verifies durability by artifact retrieval. Recovery invocations 0001 and 0002 completed, terminated, retrieved and settled, then supervision stopped on those local volume calls. Both invocations are retained and are not relaunched.

Recovery invocations 0003–0005 then completed. The campaign aggregated 24 prompts across 12 topics and 3696 forwards, recorded the registered H1–H3 exploratory estimands, verified GPU termination, settled cumulative spend at `$4.71774525`, and disabled paid execution. Stop for independent scientific analysis.
