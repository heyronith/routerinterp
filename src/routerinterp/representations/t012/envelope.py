"""Resource envelope and execution plan for future paid T012 routing work ($0 prep)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import estimate_cost, load_compute_config
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t012.spec import (
    COMBINED_MAXIMUM_USD,
    EXTRACTION_CPU_CORES,
    EXTRACTION_GPU,
    EXTRACTION_MAX_RUNTIME_SECONDS,
    EXTRACTION_MEMORY_GIB,
    EXTRACTION_STARTUP_TIMEOUT_SECONDS,
    EXTRACTION_WATCHDOG_SECONDS,
    GPU_ROUTING_EXTRACTION_AUTHORIZED,
    MODELS_VOLUME_NAME,
    PAID_EXECUTION_AUTHORIZED,
    PILOT_RECORDS,
    PREPARATION_BUDGET_USD,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    PROJECTED_EXTRACTION_ENVELOPE_USD,
    ROUTING_APP_NAME,
    ROUTING_EXTRACTION_RUN_ID,
    ROUTING_WINDOW_LAYERS,
    TASK_ID,
    VOLUME_REMOTE_PREFIX,
)


def extraction_resource_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=EXTRACTION_CPU_CORES,
        memory_gib=EXTRACTION_MEMORY_GIB,
        gpu=EXTRACTION_GPU,
        max_runtime_seconds=EXTRACTION_MAX_RUNTIME_SECONDS,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=EXTRACTION_STARTUP_TIMEOUT_SECONDS,
        max_containers=1,
        min_containers=0,
        retries=0,
        network_egress_gib=2.0,
        storage_gib_months=5.0,
        single_use_containers=True,
    )


def projected_resource_envelope() -> dict[str, Any]:
    """Justified conservative envelopes — not authorization to spend."""
    config = load_compute_config()
    spec = extraction_resource_spec()
    estimate = estimate_cost(spec, config)
    expected = float(estimate.total_usd)
    # Pilot: 120 narratives × one Path-C forward with routing persistence.
    # Floor at PROJECTED_EXTRACTION_ENVELOPE_USD with 1.5× pricing headroom.
    conservative = max(expected * 1.5, float(PROJECTED_EXTRACTION_ENVELOPE_USD))
    return {
        "ok": True,
        "task": TASK_ID,
        "preparation_budget_usd": PREPARATION_BUDGET_USD,
        "paid_execution_authorized": bool(PAID_EXECUTION_AUTHORIZED),
        "gpu_routing_extraction_authorized": bool(GPU_ROUTING_EXTRACTION_AUTHORIZED),
        "app_name": ROUTING_APP_NAME,
        "run_id": ROUTING_EXTRACTION_RUN_ID,
        "models_volume": MODELS_VOLUME_NAME,
        "volume_remote_prefix": VOLUME_REMOTE_PREFIX,
        "pilot_n_records": PILOT_RECORDS,
        "routing_window_layers": list(ROUTING_WINDOW_LAYERS),
        "extraction_gpu": {
            "resource_spec": {
                "cpu_cores": EXTRACTION_CPU_CORES,
                "memory_gib": EXTRACTION_MEMORY_GIB,
                "gpu": EXTRACTION_GPU,
                "max_runtime_seconds": EXTRACTION_MAX_RUNTIME_SECONDS,
                "startup_timeout_seconds": EXTRACTION_STARTUP_TIMEOUT_SECONDS,
                "watchdog_seconds": EXTRACTION_WATCHDOG_SECONDS,
                "max_containers": 1,
                "retries": 0,
                "single_use_containers": True,
            },
            "projected_usd": {
                "expected_from_pricing": round(expected, 6),
                "conservative_envelope_usd": round(conservative, 6),
                "justification": (
                    "One L40S Path-C co-extraction over the 120-record discovery "
                    "pilot persisting RoutingTrace at layers 8–10 for all "
                    "iterations; 1.5× Modal pricing estimate floored at "
                    f"${PROJECTED_EXTRACTION_ENVELOPE_USD:.2f}."
                ),
            },
        },
        "analysis_cpu": {
            "gpu": None,
            "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
            "justification": (
                "CPU observational analysis / bootstrap on retrieved routing "
                "artifacts after extraction; separate from GPU extract."
            ),
        },
        "combined_maximum_usd": COMBINED_MAXIMUM_USD,
        "execution_requirements": {
            "platform": "Modal",
            "detached": True,
            "persistent_launch_state": True,
            "verified_termination": True,
            "artifact_sealing": True,
            "measured_billing_by_app_id": True,
            "discovery_partition_only": True,
            "no_causal_interventions": True,
        },
        "stop": (
            "Preparation only. Stop before new paid execution for research-lead "
            "authorization."
        ),
        "pricing_retrieved_date": (config.get("pricing") or {}).get("retrieved_date"),
    }
