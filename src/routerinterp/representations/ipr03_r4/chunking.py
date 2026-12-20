"""Bounded execution chunks for IPR-03 GPU engineering and CPU analysis.

An authorization flag does not replace a chunk plan. Every chunk must have a
projected duration at or below half of the worker timeout, and the chunks must
cover the workload exactly once.
"""

from __future__ import annotations

import math
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.spec import RUNTIME_TIMEOUT_FRACTION_MAX


def build_chunk_plan(
    *,
    unit_ids: list[str],
    projected_seconds: float,
    timeout_seconds: float,
    seconds_per_unit: float | None = None,
    requested_plan: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not unit_ids:
        raise PreflightError("chunk plan requires at least one work unit")
    if len(unit_ids) != len(set(unit_ids)):
        raise PreflightError("chunk plan unit ids must be unique")
    limit = float(timeout_seconds) * float(RUNTIME_TIMEOUT_FRACTION_MAX)
    if limit <= 0:
        raise PreflightError("chunk timeout limit must be positive")
    total = float(projected_seconds)
    if not math.isfinite(total) or total < 0:
        raise PreflightError("projected duration must be finite and non-negative")
    per_unit = (
        float(seconds_per_unit)
        if seconds_per_unit is not None
        else total / len(unit_ids)
    )
    if per_unit > limit + 1e-9:
        raise PreflightError(
            f"indivisible work unit projects {per_unit:.1f}s, "
            f"above chunk limit {limit:.1f}s"
        )

    if requested_plan is None:
        capacity = len(unit_ids)
        if per_unit > 0:
            capacity = max(1, int(limit // per_unit))
        chunks = []
        for start in range(0, len(unit_ids), capacity):
            ids = unit_ids[start : start + capacity]
            chunks.append(
                {
                    "chunk_id": f"chunk_{len(chunks):04d}",
                    "unit_ids": ids,
                    "projected_seconds": per_unit * len(ids),
                }
            )
    else:
        chunks = []
        for i, chunk in enumerate(requested_plan):
            if not isinstance(chunk, dict):
                raise PreflightError("chunk plan entries must be objects")
            ids = [str(x) for x in chunk.get("unit_ids") or []]
            projected = chunk.get("projected_seconds")
            if projected is None:
                projected = per_unit * len(ids)
            chunks.append(
                {
                    "chunk_id": str(chunk.get("chunk_id") or f"chunk_{i:04d}"),
                    "unit_ids": ids,
                    "projected_seconds": float(projected),
                }
            )

    covered: list[str] = []
    for chunk in chunks:
        if not chunk["unit_ids"]:
            raise PreflightError(f"{chunk['chunk_id']} is empty")
        if float(chunk["projected_seconds"]) > limit + 1e-6:
            raise PreflightError(
                f"{chunk['chunk_id']} projects {chunk['projected_seconds']:.1f}s, "
                f"above 50% timeout limit {limit:.1f}s"
            )
        covered.extend(chunk["unit_ids"])
    if sorted(covered) != sorted(unit_ids):
        raise PreflightError("chunk plan does not cover the workload exactly once")
    return {
        "ok": True,
        "chunk_limit_seconds": limit,
        "timeout_seconds": float(timeout_seconds),
        "projected_seconds": total,
        "n_chunks": len(chunks),
        "chunks": chunks,
        "bounded": True,
        "authorization_flag_used": False,
    }
