"""Independent monitor contract for T005-S2-H full behavioral sweeps."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.campaign_monitor import default_operation_limits
from routerinterp.models.full_sweep_estimate import (
    ARC_RUN_ID,
    HS_RUN_ID,
    arc_easy_full_cost_plan,
    hellaswag_full_cost_plan,
)


def full_sweep_monitor_protocol() -> dict[str, Any]:
    limits = default_operation_limits()
    hs = hellaswag_full_cost_plan()
    arc = arc_easy_full_cost_plan()
    return {
        "task_id": "T005-S2-H-MONITOR",
        "restored_independent_monitor": True,
        "require_heartbeats": True,
        "require_verified_termination": True,
        "require_complete_dataset_coverage": True,
        "operations": {
            "hellaswag_full": {
                "run_id": HS_RUN_ID,
                "deadline_seconds": limits["hellaswag_full"],
                "aligned_with_aggregate_watchdog": (
                    abs(
                        float(limits["hellaswag_full"])
                        - float(hs["aggregate_watchdog_seconds"])
                    )
                    < 1e-9
                ),
            },
            "arc_easy_paired_full": {
                "run_id": ARC_RUN_ID,
                "deadline_seconds": limits["arc_easy_paired_full"],
                "aligned_with_aggregate_watchdog": (
                    abs(
                        float(limits["arc_easy_paired_full"])
                        - float(arc["aggregate_watchdog_seconds"])
                    )
                    < 1e-9
                ),
            },
        },
        "acceptance_gates": {
            "heartbeat_events_min": 1,
            "termination_states": ["STOPPED", "DISABLED"],
            "termination_verified": True,
            "app_id_matched": True,
            "complete_dataset_coverage": True,
        },
        "start_detached_api": "routerinterp.execution.campaign_monitor.start_detached",
        "operation_limits_seconds": {
            "hellaswag_full": limits["hellaswag_full"],
            "arc_easy_paired_full": limits["arc_easy_paired_full"],
            "hellaswag": limits["hellaswag"],
            "arc_easy": limits["arc_easy"],
        },
        "ok": True,
    }
