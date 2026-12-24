"""Production-completion findings matrix. Scientific execution remains unexecuted."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_a.costs import verify_runtime_and_reservations
from routerinterp.representations.ipr03_a.packaging import verify_isolated_replica
from routerinterp.representations.ipr03_a.records import historical_record_corrections
from routerinterp.representations.ipr03_a.replay import SCIENTIFIC_REPLAY_CRITERIA
from routerinterp.representations.ipr03_a.spec import (
    H2_H3_READOUT_ITERATION,
    PAID_EXECUTION_AUTHORIZED,
    PROPOSED_FUNCTION_TIMEOUT_SECONDS,
)


def production_findings_matrix() -> dict[str, Any]:
    replica = verify_isolated_replica()
    records = historical_record_corrections()
    cost = verify_runtime_and_reservations()
    rows = [
        {
            "id": "F1",
            "finding": (
                "Replace the refusing GPU launcher, fixture-only worker and "
                "incomplete lifecycle with proven Modal production machinery."
            ),
            "implementation": "complete_pending_audit",
            "entrypoints": [
                "modal_jobs.ipr03_a_gpu.launch_detached_gpu_pilot",
                "routerinterp.representations.ipr03_a.lifecycle.launch_pilot_campaign",
                "routerinterp.representations.ipr03_a.worker.run_path_c_worker",
            ],
            "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        },
        {
            "id": "F2",
            "finding": (
                "Load the authenticated pretrained Path-C Huginn model and use "
                "the iteration-2 T011 readout."
            ),
            "implementation": "complete_pending_audit",
            "readout_iteration": H2_H3_READOUT_ITERATION,
            "loader": "load_verified_path_c_engineering_model",
        },
        {
            "id": "F3",
            "finding": (
                "H2 uses downstream readout B-C and D-A. Complete H1 natural "
                "correspondence and family-specific H2/H3 contrasts with "
                "draw-level uncertainty."
            ),
            "implementation": "complete_pending_audit",
            "h2_outcome": "iteration_2_independent_readout",
        },
        {
            "id": "F4",
            "finding": (
                "Match and verify positive and negative perturbations separately "
                "and archive actual GPU-realized perturbations."
            ),
            "implementation": "complete_pending_audit",
        },
        {
            "id": "F5",
            "finding": (
                "Enforce full declared-window clamp/replay integrity and "
                "preregister scientific replay correspondence criteria."
            ),
            "implementation": "complete_pending_audit",
            "scientific_replay_criteria": SCIENTIFIC_REPLAY_CRITERIA,
        },
        {
            "id": "F6",
            "finding": (
                "Execute the dependency-loading pathway inside the isolated "
                "filesystem replica."
            ),
            "implementation": "complete_pending_audit",
            "executed_dependency_loading": replica["executed_dependency_loading"],
        },
        {
            "id": "F7",
            "finding": (
                "Correct the historical recovery record and preserve the "
                "integration-era P2-F1/P2-F2 failures."
            ),
            "implementation": "complete_pending_audit",
            "recovery": records["conditional_recovery_history"]["adjudication"],
            "p2f2_min_cosine": records["historical_failures"]["integration_p2f2"][
                "min_directional_cosine"
            ],
        },
        {
            "id": "F8",
            "finding": (
                "Verify actual forward counts, recurrent depth, runtime "
                "assumptions, checkpointing and cumulative reservations against "
                "the $4 ceiling."
            ),
            "implementation": "complete_pending_audit",
            "timeout_seconds": PROPOSED_FUNCTION_TIMEOUT_SECONDS,
            "sequential_peak_usd": cost["sequential_peak_usd"],
            "forwards_per_prompt": cost["forwards_per_prompt"],
        },
    ]
    return {
        "ok": True,
        "task": "T013-T016-production-completion",
        "paid_execution_authorized": False,
        "scientific_execution": "unexecuted",
        "sealed_test_accessed": False,
        "rows": rows,
        "stop": (
            "Production completion is ready for implementation verification. "
            "Stop before paid execution for owner authorization."
        ),
    }
