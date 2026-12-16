"""Precisely indexed instrumentation records (T007)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from routerinterp.architecture.reinjection import injection_operator_tensors
from routerinterp.runtime.huginn import HuginnMinimal, InjectionBoundary, RoutingIndex
from routerinterp.runtime.injection import DiagonalInputInjection
from routerinterp.runtime.moe import RoutingTrace


@dataclass
class InjectionRecord:
    """One reinjection boundary with retained / injected contributions."""

    iteration: int
    before_injection: Tensor
    after_injection: Tensor
    retained_contribution: Tensor
    injected_contribution: Tensor
    diagonal_retention_D: Tensor


@dataclass
class InstrumentationRecord:
    """Full hooked capture for one forward under a causal condition."""

    condition: str
    input_embeds: Tensor
    recurrent_init: Tensor
    end_of_core_states: dict[int, Tensor] = field(default_factory=dict)
    injection_records: list[InjectionRecord] = field(default_factory=list)
    routing: dict[RoutingIndex, RoutingTrace] = field(default_factory=dict)
    state_trajectory: dict[RoutingIndex, Tensor] = field(default_factory=dict)
    logits: Tensor | None = None
    intervention_applied: bool = False
    intervention_iteration: int | None = None
    token_positions: list[int] | None = None
    clamp_mode: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def routing_key_count(self) -> int:
        return len(self.routing)


def decompose_injection(
    inj: DiagonalInputInjection,
    before: Tensor,
    input_embeds: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return (after, retained, injected, D) for the diagonal reinjection."""
    ops = injection_operator_tensors(inj, dtype=before.dtype)
    d = ops["D"]
    retained = before * d
    injected = ops["dt"] * F.linear(input_embeds, ops["input_adapter_weight"])
    after = retained + injected
    return after, retained, injected, d


def enrich_injection_boundaries(
    model: HuginnMinimal,
    boundaries: list[InjectionBoundary],
    input_embeds: Tensor,
) -> list[InjectionRecord]:
    """Attach retained/injected contributions to captured boundaries."""
    records: list[InjectionRecord] = []
    for b in boundaries:
        _after, retained, injected, d = decompose_injection(
            model.input_injection, b.before_injection, input_embeds
        )
        records.append(
            InjectionRecord(
                iteration=int(b.iteration),
                before_injection=b.before_injection,
                after_injection=b.after_injection,
                retained_contribution=retained,
                injected_contribution=injected,
                diagonal_retention_D=d,
            )
        )
    return records


def verify_injection_against_captured(
    model: HuginnMinimal,
    record: InjectionRecord,
    input_embeds: Tensor,
    *,
    atol: float = 2e-2,
) -> dict[str, Any]:
    """Verify h' = D⊙h + dt·(W e) against a captured post-injection state."""
    recomputed, retained, injected, _d = decompose_injection(
        model.input_injection, record.before_injection, input_embeds
    )
    err_vs_captured = float(
        (recomputed.float() - record.after_injection.float()).abs().max().item()
    )
    err_vs_parts = float(
        (
            (retained + injected).float() - record.after_injection.float()
        )
        .abs()
        .max()
        .item()
    )
    return {
        "iteration": record.iteration,
        "ok": err_vs_captured <= atol and err_vs_parts <= atol,
        "atol": atol,
        "max_abs_err_vs_captured_after": err_vs_captured,
        "max_abs_err_retained_plus_injected": err_vs_parts,
        "equation": "h <- exp(-dt*a)*h + dt*(W e)",
    }


def snapshot_routing(
    routing: dict[RoutingIndex, RoutingTrace],
) -> dict[RoutingIndex, RoutingTrace]:
    """Detach/clone routing traces for clamp/replay reuse."""
    out: dict[RoutingIndex, RoutingTrace] = {}
    for key, tr in routing.items():
        out[key] = RoutingTrace(
            scores=tr.scores.detach().clone(),
            indices=tr.indices.detach().clone(),
            tokens_per_expert=tr.tokens_per_expert.detach().clone(),
            router_logits=tr.router_logits.detach().clone(),
        )
    return out


def assert_complete_measurement_records(
    record: InstrumentationRecord,
    *,
    expected_routing_sites: int | None = None,
    require_logits: bool = True,
    context: str = "measurement",
) -> dict[str, Any]:
    """Require complete, finite instrumentation tensors (T008-A).

    Rejects missing routing sites, non-finite values, empty end-of-core
    captures, or incomplete injection records before scientific use.
    """
    errors: list[str] = []

    def _finite(name: str, tensor: Tensor | None) -> None:
        if tensor is None:
            errors.append(f"{name}: missing")
            return
        if not bool(torch.isfinite(tensor.detach().float()).all().item()):
            errors.append(f"{name}: non-finite")

    _finite("input_embeds", record.input_embeds)
    _finite("recurrent_init", record.recurrent_init)
    if require_logits:
        _finite("logits", record.logits)

    if not record.end_of_core_states:
        errors.append("end_of_core_states: empty")
    for it, state in record.end_of_core_states.items():
        _finite(f"end_of_core_states[{it}]", state)

    if not record.injection_records:
        errors.append("injection_records: empty")
    for inj in record.injection_records:
        prefix = f"injection[{inj.iteration}]"
        _finite(f"{prefix}.before", inj.before_injection)
        _finite(f"{prefix}.after", inj.after_injection)
        _finite(f"{prefix}.retained", inj.retained_contribution)
        _finite(f"{prefix}.injected", inj.injected_contribution)
        _finite(f"{prefix}.D", inj.diagonal_retention_D)

    n_routing = len(record.routing)
    if expected_routing_sites is not None and n_routing != int(expected_routing_sites):
        errors.append(
            f"routing sites {n_routing} != expected {expected_routing_sites}"
        )
    if n_routing < 1:
        errors.append("routing: empty")
    for key, tr in record.routing.items():
        label = f"routing[{key}]"
        _finite(f"{label}.scores", tr.scores)
        _finite(f"{label}.indices", tr.indices.float())
        _finite(f"{label}.tokens_per_expert", tr.tokens_per_expert.float())
        _finite(f"{label}.router_logits", tr.router_logits)

    for key, state in record.state_trajectory.items():
        _finite(f"trajectory[{key}]", state)

    ok = not errors
    if not ok:
        raise ValueError(
            f"{context}: incomplete/non-finite measurement records: "
            + "; ".join(errors[:8])
            + (f" (+{len(errors) - 8} more)" if len(errors) > 8 else "")
        )
    return {
        "ok": True,
        "n_routing_sites": n_routing,
        "n_end_of_core_states": len(record.end_of_core_states),
        "n_injection_records": len(record.injection_records),
        "n_trajectory_sites": len(record.state_trajectory),
        "logits_present": record.logits is not None,
        "all_finite": True,
        "complete": True,
        "math_constants_ok": math.isfinite(float(n_routing)),
    }
