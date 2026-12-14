"""Reproducible compute-cost calculator (T005-P-R1).

Local-only planning. Does not contact Modal or authorize spend.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.models.schedule import HUGINN_500B_LOGICAL_LAYER_APPLICATIONS


@dataclass(frozen=True)
class CostInputs:
    """Explicit inputs for a measurable work package."""

    n_full_forwards: float = 0.0
    n_cached_continuations: float = 0.0
    tokens_per_full_forward: float = 200.0
    tokens_per_continuation: float = 32.0
    # Relative cost of a continuation vs a full forward of equal token length.
    continuation_cost_factor: float = 0.35
    batch_size: float = 1.0
    # Wall-clock seconds measured or assumed for one full B=1 forward.
    sec_per_full_forward_b1: float = 0.5
    gpu: str = "L40S"
    startup_seconds: float = 120.0
    debug_multiplier: float = 1.35
    storage_gib_months: float = 0.0
    network_egress_gib: float = 0.0
    cpu_core_seconds: float = 0.0
    memory_gib_seconds: float = 0.0


@dataclass(frozen=True)
class CostBreakdown:
    gpu_seconds: float
    gpu_usd: float
    cpu_usd: float
    memory_usd: float
    storage_usd: float
    egress_usd: float
    startup_usd: float
    subtotal_usd: float
    with_debug_usd: float
    effective_forwards: float
    logical_layers_per_full_forward: int
    assumptions: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_pricing(path: Path | None = None) -> dict[str, Any]:
    config_path = path or repo_root() / "configs" / "compute.toml"
    with config_path.open("rb") as handle:
        return tomllib.load(handle)["pricing"]


def load_lifetime_budget(path: Path | None = None) -> dict[str, Any]:
    config_path = path or repo_root() / "configs" / "lifetime_budget.toml"
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


def effective_forward_units(inputs: CostInputs) -> float:
    """Map full forwards + cached continuations into full-forward-equivalent units."""
    cont = (
        inputs.n_cached_continuations
        * inputs.continuation_cost_factor
        * (inputs.tokens_per_continuation / max(inputs.tokens_per_full_forward, 1e-9))
    )
    # Batching amortizes per-example GPU time only after validated equivalence.
    batched_full = inputs.n_full_forwards / max(inputs.batch_size, 1.0)
    batched_cont = cont / max(inputs.batch_size, 1.0)
    return batched_full + batched_cont


def estimate_package_cost(
    inputs: CostInputs,
    *,
    pricing: dict[str, Any] | None = None,
) -> CostBreakdown:
    pricing = pricing or load_pricing()
    gpu_rates = pricing["gpu_usd_per_sec"]
    if inputs.gpu not in gpu_rates:
        raise KeyError(f"unknown gpu {inputs.gpu!r}; known={sorted(gpu_rates)}")
    gpu_rate = float(gpu_rates[inputs.gpu])
    units = effective_forward_units(inputs)
    gpu_seconds = units * inputs.sec_per_full_forward_b1 + inputs.startup_seconds
    gpu_usd = gpu_seconds * gpu_rate
    cpu_usd = inputs.cpu_core_seconds * float(pricing["cpu_usd_per_core_per_sec"])
    memory_usd = inputs.memory_gib_seconds * float(
        pricing["memory_usd_per_gib_per_sec"]
    )
    storage_usd = inputs.storage_gib_months * float(
        pricing["volume_usd_per_gib_per_month"]
    )
    egress_usd = inputs.network_egress_gib * float(
        pricing["network_egress_usd_per_gib"]
    )
    startup_usd = inputs.startup_seconds * gpu_rate
    subtotal = gpu_usd + cpu_usd + memory_usd + storage_usd + egress_usd
    with_debug = subtotal * inputs.debug_multiplier
    return CostBreakdown(
        gpu_seconds=gpu_seconds,
        gpu_usd=gpu_usd,
        cpu_usd=cpu_usd,
        memory_usd=memory_usd,
        storage_usd=storage_usd,
        egress_usd=egress_usd,
        startup_usd=startup_usd,
        subtotal_usd=subtotal,
        with_debug_usd=with_debug,
        effective_forwards=units,
        logical_layers_per_full_forward=HUGINN_500B_LOGICAL_LAYER_APPLICATIONS,
        assumptions={
            "gpu": inputs.gpu,
            "gpu_usd_per_sec": gpu_rate,
            "sec_per_full_forward_b1": inputs.sec_per_full_forward_b1,
            "continuation_cost_factor": inputs.continuation_cost_factor,
            "batch_size": inputs.batch_size,
            "debug_multiplier": inputs.debug_multiplier,
            "pricing_retrieved_date": pricing.get("retrieved_date"),
        },
    )


def planning_scenario_table(
    *,
    sec_per_full_forward_b1: float = 0.5,
    gpu: str = "L40S",
) -> dict[str, CostBreakdown]:
    """Default planning scenarios for documentation and tests."""
    scenarios = {
        "engineering_smoke_1k_full": CostInputs(
            n_full_forwards=1000,
            sec_per_full_forward_b1=sec_per_full_forward_b1,
            gpu=gpu,
            startup_seconds=300,
        ),
        "h1_pilot_cached": CostInputs(
            n_full_forwards=500,
            n_cached_continuations=8000,
            sec_per_full_forward_b1=sec_per_full_forward_b1,
            gpu=gpu,
            continuation_cost_factor=0.35,
            startup_seconds=600,
        ),
        "h2_pilot_cached": CostInputs(
            n_full_forwards=800,
            n_cached_continuations=12000,
            sec_per_full_forward_b1=sec_per_full_forward_b1,
            gpu=gpu,
            continuation_cost_factor=0.40,
            startup_seconds=600,
        ),
        "hellaswag_staged_1k": CostInputs(
            n_full_forwards=1000,
            tokens_per_full_forward=256,
            sec_per_full_forward_b1=sec_per_full_forward_b1 * 1.2,
            gpu=gpu,
            startup_seconds=300,
        ),
    }
    return {name: estimate_package_cost(inp) for name, inp in scenarios.items()}
