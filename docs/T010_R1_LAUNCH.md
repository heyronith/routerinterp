# T010-R1 targeted launch correction

**Status:** implemented for independent audit.  
**Baseline:** `070a0ed51b59178b313fbe15ac1a2e43daf333ac`  
**Additional expenditure:** `$0`.

T010 created a detached Modal app, then spawned after `app.run(detach=True)` had already exited. Spawn failed because the App was no longer running.

T010-R1 keeps the T008 pattern: the detached `app.run` context stays open through app-ID registration, monitor acknowledgment, and `Function.spawn`. Spawn outside that running context is refused.

Automatic ledger resets were removed. The T010 consume of `$0.8055676` remains recorded. The original cumulative ceiling remains `$1.00`. Modal billing for `ap-6QgHwZbZK9Nlpm9n4zxAhA` was unavailable at reconciliation time, so remaining billed headroom under that ceiling is not computed. This task authorizes no additional spend and no retry.

The six predetermined smoke narratives, locked numerical policy, and scientific acceptance criteria are unchanged. Full extraction remains disabled.
