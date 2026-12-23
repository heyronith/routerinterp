"""Itemized remaining-campaign ceilings bound to launcher reservations."""

from __future__ import annotations

import math
from typing import Any

from routerinterp.representations.ipr03_integration.workload import workload_assessment
from routerinterp.representations.ipr03_r4.benchmark import GPU_HOURLY_USD

PAID_EXECUTION_AUTHORIZED = False


def _ceil_cents(value: float) -> float:
    return math.ceil(float(value) * 100.0) / 100.0


def timeout_cost(timeout_seconds: float) -> float:
    return float(timeout_seconds) / 3600.0 * GPU_HOURLY_USD


def integration_budget() -> dict[str, Any]:
    assessment = workload_assessment()
    stages = {}
    for key, stage_name in (
        ("reextraction", "routing_reextraction"),
        ("engineering", "gpu_engineering_validation"),
    ):
        block = assessment[key]
        n_chunks = int(block["chunk_plan"]["n_chunks"])
        timeout = float(block["timeout_seconds"])
        projected = float(block["projected_usd"])
        # A fail-closed reservation must cover the invocation timeout, and the
        # stage ceiling must cover every chunk reservation before settlement.
        reserved = _ceil_cents(n_chunks * timeout_cost(timeout))
        ceiling = max(_ceil_cents(projected * 1.5), reserved)
        # Failed re-extraction launches retain timeout reservations until Modal
        # billing appears. Recovery therefore needs two extra timeout holds on
        # that stage, still inside the owner $10 authorization.
        recovery_ceiling = ceiling
        if stage_name == "routing_reextraction":
            recovery_ceiling = _ceil_cents(ceiling + 2.0 * timeout_cost(timeout))
        stages[stage_name] = {
            "projected_usd": projected,
            "n_invocations": n_chunks,
            "timeout_seconds": timeout,
            "timeout_cost_usd": timeout_cost(timeout),
            "ceiling_usd": ceiling,
            "recovery_ceiling_usd": recovery_ceiling,
            "resource": block["resource"],
        }
    stages["integrated_routing_and_natural_contrasts"] = {
        "projected_usd": 0.0,
        "ceiling_usd": 0.0,
        "resource": {"local": True},
    }
    stages["f1_f4_evidence_assembly"] = {
        "projected_usd": 0.0,
        "ceiling_usd": 0.0,
        "resource": {"local": True},
    }
    cumulative = (
        stages["routing_reextraction"]["ceiling_usd"]
        + stages["gpu_engineering_validation"]["ceiling_usd"]
    )
    recovery_cumulative = (
        stages["routing_reextraction"]["recovery_ceiling_usd"]
        + stages["gpu_engineering_validation"]["recovery_ceiling_usd"]
    )
    return {
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "stages": stages,
        "cumulative_ceiling_usd": cumulative,
        "recovery_cumulative_ceiling_usd": recovery_cumulative,
        "owner_additional_expenditure_usd": 10.0,
        "outstanding_benchmark_usd": 0.0,
        "note": (
            "Ceilings cover projected cost and the fail-closed timeout reservation "
            "for every chunk. They do not authorize expenditure."
        ),
    }


def integration_stage_limits() -> dict[str, dict[str, Any]]:
    budget = integration_budget()
    limits = {}
    for stage, block in budget["stages"].items():
        if stage not in {"routing_reextraction", "gpu_engineering_validation"}:
            continue
        limits[stage] = {
            "timeout_seconds": int(block["timeout_seconds"]),
            "ceiling_usd": float(block["recovery_ceiling_usd"]),
            "hourly_usd": GPU_HOURLY_USD,
            "resource": "gpu",
            "gpu": "L40S",
        }
    return limits
