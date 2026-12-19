#!/usr/bin/env python3
"""Launch + monitor one authorized T011-R2 CPU analysis ($2.50 envelope)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Ensure execute env is set before imports that may check flags.
os.environ["T011_R2_CPU_ANALYSIS_EXECUTE"] = "1"
os.environ.pop("ROUTERINTERP_ROOT", None)

# Repo root on sys.path so ``modal_jobs`` imports resolve (same as pytest).
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from routerinterp.datasets.paths import repo_root  # noqa: E402
from routerinterp.representations.t011_r2.execute_cpu_analysis import (  # noqa: E402
    ProductionCpuAnalysisBackend,
    launch_detached_cpu_analysis,
    monitor_and_retrieve_cpu_analysis_from_state,
)
from routerinterp.representations.t011_r2.expenditure import (  # noqa: E402
    fetch_all_workspace_billing,
)
from routerinterp.representations.t011_r2.spec import (  # noqa: E402
    ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
    CPU_ANALYSIS_AUTHORIZED,
    TASK_ID,
)


def main() -> int:
    if not CPU_ANALYSIS_AUTHORIZED:
        print("CPU_ANALYSIS_AUTHORIZED=False; refuse launch", file=sys.stderr)
        return 2
    root = repo_root()
    # Runtime artifacts under results/ (gitignored) so provenance stays clean.
    out = root / "results" / "t011_r2_cpu_analysis"
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "launch_state.json"
    retrieve_dest = out / "retrieved"
    backend = ProductionCpuAnalysisBackend()

    def _live_billing() -> dict:
        return fetch_all_workspace_billing()

    print(
        json.dumps(
            {
                "phase": "launch",
                "task": TASK_ID,
                "envelope_usd": ANALYSIS_CPU_PROJECTED_ENVELOPE_USD,
                "state_path": str(state_path),
            }
        ),
        flush=True,
    )
    launch = launch_detached_cpu_analysis(
        backend=backend,
        state_path=state_path,
        billing_fetch_fn=_live_billing,
        billing_unique=None,
    )
    (out / "launch.json").write_text(
        json.dumps(launch, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "phase": "launched",
                "app_id": launch["app_id"],
                "function_call_id": launch["function_call_id"],
                "git_commit_sha": launch["git_commit_sha"],
                "launch_state_path": launch["launch_state_path"],
            }
        ),
        flush=True,
    )

    print(
        json.dumps({"phase": "monitor_retrieve_bill", "started_at": time.time()}),
        flush=True,
    )
    result = monitor_and_retrieve_cpu_analysis_from_state(
        state_path=state_path,
        backend=backend,
        retrieve_dest=retrieve_dest,
        billing_fetch_fn=_live_billing,
        billing_unique=None,
        poll_sleep_seconds=5.0,
        max_polls=50_000,
        require_genuine=True,
    )
    (out / "monitor_retrieve_billing.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "phase": "complete",
                "ok": result.get("ok"),
                "app_id": result.get("app_id"),
                "measured_usd": (result.get("billing") or {})
                .get("billing", {})
                .get("measured_usd"),
                "genuine_analysis_executed": result.get("genuine_analysis_executed"),
                "verified_termination": (result.get("monitor") or {}).get(
                    "verified_termination"
                ),
            }
        ),
        flush=True,
    )
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
