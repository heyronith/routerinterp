# T010-R1 targeted launch correction

**Baseline:** `070a0ed51b59178b313fbe15ac1a2e43daf333ac`  
**Additional expenditure:** `$0`.  
**Paid execution:** none.  
**Automatic retry:** none.

The T010 spawn failure occurred because `Function.spawn` ran after `app.run(detach=True)` had already exited. T010-R1 keeps app creation, monitor registration, app-ID acknowledgment, and spawn inside one active detached app context, matching the successful T008 pattern. Spawn outside that running context is refused and covered by regression tests.

Automatic ledger resets were removed. The preserved consume remains `$0.8055676` for `T010-A-pretrained-extraction-smoke`.

Modal billing for `ap-6QgHwZbZK9Nlpm9n4zxAhA` was queried after the 15:00 UTC hour closed. Reports published T008 rows only. Billing for the T010 app remains unavailable and is not reported as `$0`. Remaining permissible expenditure under the original `$1` cumulative ceiling cannot be computed from actual billing until that row publishes. This task authorizes `$0` additional spend.

The six predetermined narratives, locked numerical policy, and scientific acceptance criteria are unchanged. Full extraction remains disabled. Stop for independent audit.
