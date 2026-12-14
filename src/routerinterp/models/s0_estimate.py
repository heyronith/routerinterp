"""T005-S0 maximum cost estimates (full authorized runtimes; local only)."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.models.checkpoint import build_fetch_plan, plan_as_dict
from routerinterp.models.pins import load_huginn_pins

WORKSPACE_ID = "ronithworks"
CAMPAIGN_CAP_USD = 5.0
SMOKE_GPU = "L40S"


def watchdog_seconds_for_spec(spec: ResourceSpec) -> float:
    """Aggregate watchdog limit — must equal estimate billable seconds."""
    return float(estimate_cost(spec).billable_seconds)


def volume_create_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=1.0,
        memory_gib=2.0,
        gpu=None,
        max_runtime_seconds=120.0,
        startup_overhead_seconds=60.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=60.0,
        storage_gib_months=20.0,
        network_egress_gib=0.0,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def image_create_spec() -> ResourceSpec:
    """Standard pip torch/safetensors/tokenizers image — no custom CUDA compile."""
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=16.0,
        gpu=None,
        max_runtime_seconds=600.0,
        startup_overhead_seconds=180.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=180.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def checkpoint_download_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=16.0,
        gpu=None,
        max_runtime_seconds=2400.0,
        startup_overhead_seconds=120.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=20.0,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def l40s_smoke_spec() -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu=SMOKE_GPU,
        max_runtime_seconds=900.0,
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def _estimate_dict(spec: ResourceSpec) -> dict[str, Any]:
    estimate = estimate_cost(spec)
    watchdog = watchdog_seconds_for_spec(spec)
    return {
        "resource": spec.__dict__,
        "billable_seconds": estimate.billable_seconds,
        "aggregate_watchdog_seconds": watchdog,
        "watchdog_matches_billable": abs(watchdog - estimate.billable_seconds)
        < 1e-9,
        "breakdown_usd": {
            "gpu": estimate.gpu_usd,
            "cpu": estimate.cpu_usd,
            "memory": estimate.memory_usd,
            "storage": estimate.storage_usd,
            "network": estimate.network_usd,
        },
        "total_usd": estimate.total_usd,
        "pricing_retrieved_date": estimate.pricing_retrieved_date,
        "pricing_source_url": estimate.pricing_source_url,
        "notes": estimate.notes,
    }


def t005s0_cost_plan() -> dict[str, Any]:
    """Maximum estimated costs using full authorized runtimes + overheads."""
    ops = {
        "volume_create": _estimate_dict(volume_create_spec()),
        "image_create": _estimate_dict(image_create_spec()),
        "checkpoint_download": _estimate_dict(checkpoint_download_spec()),
        "l40s_smoke": _estimate_dict(l40s_smoke_spec()),
    }
    combined = sum(float(ops[k]["total_usd"]) for k in ops)
    pins = load_huginn_pins()
    plan = build_fetch_plan(pins)
    watchdog_reconciled = all(
        bool(ops[k]["watchdog_matches_billable"]) for k in ops
    )
    return {
        "workspace_id": WORKSPACE_ID,
        "campaign_cap_usd": CAMPAIGN_CAP_USD,
        "combined_maximum_estimated_usd": combined,
        "within_campaign_cap": combined <= CAMPAIGN_CAP_USD,
        "watchdog_reconciled_with_estimates": watchdog_reconciled,
        "operations": ops,
        "checkpoint_plan": plan_as_dict(plan),
        "smoke_enforceable_limits": {
            "timeout_seconds": 900,
            "startup_timeout_seconds": 300,
            "retries": 0,
            "max_containers": 1,
            "gpu": SMOKE_GPU,
        },
        "custom_cuda": False,
        "fa3": False,
        "estimation_basis": (
            "Full authorized max_runtime_seconds + conservative startup "
            "(max of overhead, startup_timeout, floor) + scaledown_window; "
            "includes CPU, memory, GPU, storage GiB-months, network egress, "
            "and standard PyTorch image creation (no FA3 compile). "
            "Aggregate watchdog wall-clock equals billable_seconds "
            "(no unpaid buffer)."
        ),
        "activated": False,
        "launched": False,
    }
