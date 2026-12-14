"""Huginn execution schedule helpers (T005-P-R1)."""

from __future__ import annotations

from collections.abc import Sequence


def build_huginn_execution_schedule(
    *,
    num_layers: int = 28,
    prelude_layers: int = 8,
    recurrent_layers: int = 12,
    coda_layers: int = 8,
    loop_times: int = 8,
) -> tuple[int, ...]:
    """Return physical-layer IDs in execution order.

    Matches xLLM ``build_loop_execution_schedule`` for hierarchical_state=none:
    prelude once, recurrent block ``loop_times`` times, coda once.
    """
    if prelude_layers + recurrent_layers + coda_layers != num_layers:
        raise ValueError("prelude + recurrent + coda must equal num_layers")
    if loop_times < 1:
        raise ValueError("loop_times must be positive")
    start = prelude_layers
    end = prelude_layers + recurrent_layers
    prefix = tuple(range(start))
    loop = tuple(range(start, end))
    suffix = tuple(range(end, num_layers))
    return prefix + loop * loop_times + suffix


def logical_layer_application_count(schedule: Sequence[int] | None = None) -> int:
    """Count logical Transformer-block applications for the Huginn-500B schedule."""
    if schedule is None:
        schedule = build_huginn_execution_schedule()
    return len(schedule)


HUGINN_500B_LOGICAL_LAYER_APPLICATIONS = logical_layer_application_count()
