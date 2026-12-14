"""Reproducible compute-cost calculator (T005-P-R1; audited T005-M).

Local-only planning. Does not contact Modal or authorize spend.

Batch throughput must be measured or scenario-specified — never assumed linear
in batch size. H1 vs H2 continuation kinds are distinct.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.models.schedule import HUGINN_500B_LOGICAL_LAYER_APPLICATIONS


class ContinuationKind(StrEnum):
    """Cached continuation scope (T005-M audit).

    H1: resume after shared prefix and run only the early next-iteration
    measurement window (provisional: first three recurrent-core layers) —
    sequence length of the full prompt is preserved; only compute is truncated.
    H2/H3: full-tail continuation through remaining recurrent iterations + coda
    at the original sequence length.
    """

    NONE = "none"
    H1_THREE_LAYER = "h1_three_layer"
    H2_FULL_TAIL = "h2_full_tail"


@dataclass(frozen=True)
class CostInputs:
    """Explicit inputs for a measurable work package."""

    n_full_forwards: float = 0.0
    n_cached_continuations: float = 0.0
    continuation_kind: ContinuationKind = ContinuationKind.NONE
    tokens_per_sequence: float = 200.0  # preserved original sequence length
    # Relative GPU-seconds of one continuation vs one full forward (same seq len).
    # Must be measured or scenario-documented — defaults are labeled estimates.
    continuation_cost_factor: float | None = None
    # Wall-clock seconds for one full B=1 forward (measured or scenario).
    sec_per_full_forward_b1: float = 0.5
    # Measured/scenario seconds per batched forward call (processes ``batch_size``
    # examples). If None, batching is not applied (no linear speedup assumption).
    sec_per_batched_forward: float | None = None
    batch_size: float = 1.0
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
    n_full_forward_calls: float
    n_continuation_calls: float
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


def default_continuation_cost_factor(kind: ContinuationKind) -> float:
    """Scenario defaults — not measured throughput."""
    if kind == ContinuationKind.H1_THREE_LAYER:
        # ~3 of 12 recurrent layers in one iteration, plus injection — estimate.
        return 0.12
    if kind == ContinuationKind.H2_FULL_TAIL:
        # Remaining recurrent iters + coda after a cached prefix — estimate.
        return 0.55
    return 0.0


def _validate_cost_inputs(inputs: CostInputs) -> None:
    if inputs.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if inputs.n_full_forwards < 0 or inputs.n_cached_continuations < 0:
        raise ValueError("forward/continuation counts must be non-negative")
    if inputs.sec_per_full_forward_b1 <= 0:
        raise ValueError("sec_per_full_forward_b1 must be positive")
    if (
        inputs.sec_per_batched_forward is not None
        and inputs.sec_per_batched_forward <= 0
    ):
        raise ValueError("sec_per_batched_forward must be positive when set")
    if inputs.startup_seconds < 0:
        raise ValueError("startup_seconds must be non-negative")
    if inputs.debug_multiplier <= 0:
        raise ValueError("debug_multiplier must be positive")
    if inputs.tokens_per_sequence <= 0:
        raise ValueError("tokens_per_sequence must be positive")


def _ceil_calls(n_examples: float, batch_size: float) -> float:
    """Integer number of forward *calls* (ceil); never a fractional call count."""
    if n_examples == 0:
        return 0.0
    return float(math.ceil(n_examples / batch_size))


def _forward_call_seconds(inputs: CostInputs) -> float:
    """Seconds for one forward *call* (may cover batch_size examples)."""
    if inputs.sec_per_batched_forward is not None:
        return float(inputs.sec_per_batched_forward)
    if inputs.batch_size != 1.0:
        raise ValueError(
            "batch_size > 1 requires sec_per_batched_forward "
            "(measured or scenario); linear speedup is not assumed"
        )
    return float(inputs.sec_per_full_forward_b1)


def estimate_package_cost(
    inputs: CostInputs,
    *,
    pricing: dict[str, Any] | None = None,
) -> CostBreakdown:
    _validate_cost_inputs(inputs)
    pricing = pricing or load_pricing()
    gpu_rates = pricing["gpu_usd_per_sec"]
    if inputs.gpu not in gpu_rates:
        raise KeyError(f"unknown gpu {inputs.gpu!r}; known={sorted(gpu_rates)}")
    gpu_rate = float(gpu_rates[inputs.gpu])

    call_sec = _forward_call_seconds(inputs)
    # Number of forward *calls*: ceil of examples / batch_size (not fractional).
    full_calls = _ceil_calls(inputs.n_full_forwards, inputs.batch_size)
    cont_factor = (
        inputs.continuation_cost_factor
        if inputs.continuation_cost_factor is not None
        else default_continuation_cost_factor(inputs.continuation_kind)
    )
    cont_calls = _ceil_calls(inputs.n_cached_continuations, inputs.batch_size)
    gpu_seconds = (
        full_calls * call_sec
        + cont_calls * call_sec * cont_factor
        + inputs.startup_seconds
    )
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
        n_full_forward_calls=full_calls,
        n_continuation_calls=cont_calls,
        logical_layers_per_full_forward=HUGINN_500B_LOGICAL_LAYER_APPLICATIONS,
        assumptions={
            "gpu": inputs.gpu,
            "gpu_usd_per_sec": gpu_rate,
            "sec_per_full_forward_b1": inputs.sec_per_full_forward_b1,
            "sec_per_batched_forward": inputs.sec_per_batched_forward,
            "batch_size": inputs.batch_size,
            "batching_model": (
                "measured_or_scenario_call_seconds"
                if inputs.sec_per_batched_forward is not None
                else "b1_only"
            ),
            "continuation_kind": inputs.continuation_kind.value,
            "continuation_cost_factor": cont_factor,
            "tokens_per_sequence_preserved": inputs.tokens_per_sequence,
            "debug_multiplier": inputs.debug_multiplier,
            "pricing_retrieved_date": pricing.get("retrieved_date"),
            "linear_batch_speedup_assumed": False,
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
        "h1_pilot_three_layer_cache": CostInputs(
            n_full_forwards=500,
            n_cached_continuations=8000,
            continuation_kind=ContinuationKind.H1_THREE_LAYER,
            sec_per_full_forward_b1=sec_per_full_forward_b1,
            gpu=gpu,
            startup_seconds=600,
        ),
        "h2_pilot_full_tail_cache": CostInputs(
            n_full_forwards=800,
            n_cached_continuations=12000,
            continuation_kind=ContinuationKind.H2_FULL_TAIL,
            sec_per_full_forward_b1=sec_per_full_forward_b1,
            gpu=gpu,
            startup_seconds=600,
        ),
        "hellaswag_staged_1k": CostInputs(
            n_full_forwards=1000,
            tokens_per_sequence=256,
            sec_per_full_forward_b1=sec_per_full_forward_b1 * 1.2,
            gpu=gpu,
            startup_seconds=300,
        ),
        "batched_scenario_example": CostInputs(
            n_full_forwards=1000,
            batch_size=4,
            # Explicit scenario: one call of B=4 takes 1.6× a B=1 forward
            # (not 4× and not 1× — must be measured later).
            sec_per_full_forward_b1=sec_per_full_forward_b1,
            sec_per_batched_forward=sec_per_full_forward_b1 * 1.6,
            gpu=gpu,
            startup_seconds=300,
        ),
    }
    return {name: estimate_package_cost(inp) for name, inp in scenarios.items()}


def reconcile_resource_vs_personal(
    *,
    gross_resource_usd: float,
    credits_applied_usd: float,
    max_credits: float = 30.0,
) -> dict[str, float]:
    """Distinguish gross resource, credits, and net personal without double count."""
    credits = min(max(credits_applied_usd, 0.0), max_credits)
    credits = min(credits, max(gross_resource_usd, 0.0))
    net_personal = max(gross_resource_usd - credits, 0.0)
    return {
        "gross_resource_usd": gross_resource_usd,
        "credits_applied_usd": credits,
        "net_personal_expenditure_usd": net_personal,
        "sum_check_usd": credits + net_personal,
    }
