"""Synchronized throughput measurements (T005-S2-B-R2).

Accepts an externally loaded pretrained Huginn model. Tiny fixtures are used
only when ``model`` is omitted (local unit tests).

H1 and H2 prefix construction are measured at their corresponding recurrence
boundaries, separately from H1/H2 continuations.
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Literal

import torch
from torch import nn

from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.huginn import HuginnMinimal

S1_SMOKE_FORWARD_SECONDS = 0.7572302450000024
S1_SMOKE_TOKENS = 8

SEQUENCE_LENGTHS: tuple[int, ...] = (32, 128, 256)
ModeName = Literal[
    "full_forward",
    "h1_prefix_construction",
    "h2_prefix_construction",
    "h1_continuation",
    "h2_continuation",
]
MODES: tuple[ModeName, ...] = (
    "full_forward",
    "h1_prefix_construction",
    "h2_prefix_construction",
    "h1_continuation",
    "h2_continuation",
)

# Back-compat alias used by older callers/tests that still say "prefix_construction".
LEGACY_PREFIX_MODE = "prefix_construction"


# Pretrained Huginn uses loop_times=8; calibrate H1 after four completed
# recurrences (mid-depth). Tiny fixtures with fewer loops fall back to 0.
H1_CALIBRATION_COMPLETED_RECURRENCES = 4


def h1_prefix_boundary(model: HuginnMinimal) -> int:
    """H1 prefix/continuation boundary for calibration.

    Prefers four completed recurrences when ``loop_times`` allows; otherwise 0
    (tiny fixtures with ``loop_times <= 4``).
    """
    target = H1_CALIBRATION_COMPLETED_RECURRENCES
    if model.cfg.loop_times > target:
        return target
    return 0


def h2_prefix_boundary(model: HuginnMinimal) -> int:
    """H2 prefix: midpoint completed recurrences before full-tail continuation."""
    return max(model.cfg.loop_times // 2, 0)


def throughput_benchmark_protocol() -> dict[str, Any]:
    """Return the locked throughput benchmark matrix."""
    matrix = []
    for seq in SEQUENCE_LENGTHS:
        matrix.append(
            {
                "sequence_length": seq,
                "modes": [
                    {
                        "mode": "full_forward",
                        "description": (
                            "Full Huginn forward (112 logical layers) B=1 BF16"
                        ),
                        "measure": [
                            "wall_seconds",
                            "tokens_per_s",
                            "peak_gpu_memory_bytes",
                            "wall_seconds_samples",
                        ],
                    },
                    {
                        "mode": "h1_prefix_construction",
                        "description": (
                            "build_prefix_cache for H1 boundary "
                            "(completed_recurrences="
                            f"{H1_CALIBRATION_COMPLETED_RECURRENCES} when "
                            "loop_times allows; else 0; kind=h1_three_layer)"
                        ),
                        "measure": [
                            "wall_seconds",
                            "peak_gpu_memory_bytes",
                            "wall_seconds_samples",
                            "completed_recurrences",
                        ],
                    },
                    {
                        "mode": "h2_prefix_construction",
                        "description": (
                            "build_prefix_cache for H2 boundary "
                            "(completed_recurrences=loop_times//2, kind=h2_full_tail)"
                        ),
                        "measure": [
                            "wall_seconds",
                            "peak_gpu_memory_bytes",
                            "wall_seconds_samples",
                            "completed_recurrences",
                        ],
                    },
                    {
                        "mode": "h1_continuation",
                        "description": (
                            "H1 three-layer continuation from H1-boundary "
                            "prefix (prefix time excluded)"
                        ),
                        "measure": [
                            "wall_seconds",
                            "tokens_per_s",
                            "peak_gpu_memory_bytes",
                            "continuation_cost_factor_vs_full",
                            "wall_seconds_samples",
                        ],
                    },
                    {
                        "mode": "h2_continuation",
                        "description": (
                            "H2 full-tail continuation from H2-boundary "
                            "prefix (prefix time excluded)"
                        ),
                        "measure": [
                            "wall_seconds",
                            "tokens_per_s",
                            "peak_gpu_memory_bytes",
                            "continuation_cost_factor_vs_full",
                            "wall_seconds_samples",
                        ],
                    },
                ],
            }
        )
    return {
        "task_id": "T005-S2-B-R2-THR",
        "gpu": "L40S",
        "dtype": "bfloat16",
        "batch_size": 1,
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "modes": list(MODES),
        "matrix": matrix,
        "repeats_per_cell": 3,
        "warmup_runs": 1,
        "synchronized": True,
        "h1_h2_prefix_at_corresponding_boundaries": True,
        "prefix_h1_h2_measured_separately": True,
        "accepts_external_model": True,
        "tiny_fixture_only_when_model_omitted": True,
        "calibration_from_s1_smoke": {
            "forward_seconds": S1_SMOKE_FORWARD_SECONDS,
            "tokens": S1_SMOKE_TOKENS,
        },
        "outputs_required": [
            "raw wall_seconds_samples per cell",
            "peak_gpu_memory_bytes when CUDA available",
            "H1 and H2 prefix construction at corresponding boundaries",
            "H1 and H2 continuation_cost_factor vs full at each seq length",
            "routing equivalence vs independent functional reference",
        ],
        "executed": False,
    }


def smoke_linear_sec_per_full_forward(seq_len: int) -> float:
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    return float(S1_SMOKE_FORWARD_SECONDS * (seq_len / float(S1_SMOKE_TOKENS)))


def conservative_sec_per_full_forward(seq_len: int) -> float:
    return float(smoke_linear_sec_per_full_forward(seq_len) * 1.25)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_memory_bytes() -> int | None:
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated())


def _resolve_model(
    model: HuginnMinimal | nn.Module | None,
    *,
    seed: int,
    device: str | torch.device,
) -> HuginnMinimal:
    if model is not None:
        if not isinstance(model, HuginnMinimal):
            raise TypeError(
                "model must be HuginnMinimal (externally loaded pretrained "
                f"or fixture); got {type(model)!r}"
            )
        return model
    return build_tiny_huginn(seed=seed, device=device)


def _prefix_kind_and_completed(
    model: HuginnMinimal, mode: ModeName | str
) -> tuple[str, int]:
    if mode in {"h1_prefix_construction", "h1_continuation"}:
        return "h1_three_layer", h1_prefix_boundary(model)
    if mode in {"h2_prefix_construction", "h2_continuation", LEGACY_PREFIX_MODE}:
        return "h2_full_tail", h2_prefix_boundary(model)
    raise ValueError(f"mode {mode} has no prefix kind")


@torch.inference_mode()
def measure_throughput_cell(
    *,
    seq_len: int,
    mode: ModeName | str,
    model: HuginnMinimal | None = None,
    tokens: torch.Tensor | None = None,
    repeats: int = 3,
    warmup: int = 1,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Measure one (seq_len, mode) cell with synchronized wall timing."""
    if seq_len < 1:
        raise ValueError(f"invalid seq_len {seq_len}")
    if mode == LEGACY_PREFIX_MODE:
        mode = "h2_prefix_construction"
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    used_fixture = model is None
    model = _resolve_model(model, seed=seed, device=device)
    model_device = next(model.parameters()).device
    if tokens is None:
        tokens = torch.randint(
            0, model.cfg.vocab_size, (1, seq_len), device=model_device
        )
    else:
        tokens = tokens.to(device=model_device)
        if tokens.shape[-1] != seq_len:
            raise ValueError(f"tokens length {tokens.shape[-1]} != seq_len {seq_len}")

    kind: str | None = None
    completed: int | None = None
    prebuilt_cache = None
    if mode != "full_forward":
        kind, completed = _prefix_kind_and_completed(model, mode)
        if mode in {"h1_continuation", "h2_continuation"}:
            prebuilt_cache = model.build_prefix_cache(
                tokens, kind=kind, completed_recurrences=completed
            )

    def _once() -> None:
        if mode == "full_forward":
            model(tokens)
            return
        assert kind is not None and completed is not None
        if mode in {"h1_prefix_construction", "h2_prefix_construction"}:
            model.build_prefix_cache(tokens, kind=kind, completed_recurrences=completed)
            return
        assert prebuilt_cache is not None
        model.continue_from_cache(prebuilt_cache)

    for _ in range(warmup):
        _once()
        _sync_cuda()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    times: list[float] = []
    for _ in range(repeats):
        _sync_cuda()
        t0 = time.perf_counter()
        _once()
        _sync_cuda()
        times.append(time.perf_counter() - t0)

    mean = statistics.fmean(times) if times else 0.0
    std = statistics.pstdev(times) if len(times) > 1 else 0.0
    out: dict[str, Any] = {
        "sequence_length": seq_len,
        "mode": mode,
        "repeats": repeats,
        "warmup": warmup,
        "wall_seconds_mean": mean,
        "wall_seconds_std": std,
        "wall_seconds_samples": list(times),
        "tokens_per_s": float(seq_len) / mean if mean > 0 else 0.0,
        "peak_gpu_memory_bytes": _peak_memory_bytes(),
        "device": str(model_device),
        "used_tiny_fixture": used_fixture,
        "external_model": not used_fixture,
    }
    if mode in {
        "h1_prefix_construction",
        "h2_prefix_construction",
        "h1_continuation",
        "h2_continuation",
    }:
        out["prefix_kind"] = kind
        out["completed_recurrences"] = completed
    return out


@torch.inference_mode()
def measure_throughput_matrix(
    *,
    sequence_lengths: tuple[int, ...] = SEQUENCE_LENGTHS,
    model: HuginnMinimal | None = None,
    repeats: int = 3,
    warmup: int = 1,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Synchronized matrix including H1/H2 prefix at corresponding boundaries."""
    used_fixture = model is None
    resolved = _resolve_model(model, seed=seed, device=device)
    cells: list[dict[str, Any]] = []
    for seq in sequence_lengths:
        tokens = torch.randint(
            0,
            resolved.cfg.vocab_size,
            (1, seq),
            device=next(resolved.parameters()).device,
        )
        per_mode: dict[str, dict[str, Any]] = {}
        for mode in MODES:
            cell = measure_throughput_cell(
                seq_len=seq,
                mode=mode,
                model=resolved,
                tokens=tokens,
                repeats=repeats,
                warmup=warmup,
                seed=seed,
                device=device,
            )
            cells.append(cell)
            per_mode[mode] = cell
        full = float(per_mode["full_forward"]["wall_seconds_mean"])
        for mode in ("h1_continuation", "h2_continuation"):
            cont = float(per_mode[mode]["wall_seconds_mean"])
            factor = (cont / full) if full > 0 else None
            for cell in cells:
                if cell["sequence_length"] == seq and cell["mode"] == mode:
                    cell["continuation_cost_factor_vs_full"] = factor
                    cell["prefix_excluded_from_continuation"] = True
    return {
        "task_id": "T005-S2-B-R2-THR-MEASURE",
        "synchronized": True,
        "sequence_lengths": list(sequence_lengths),
        "modes": list(MODES),
        "cells": cells,
        "executed": True,
        "used_tiny_fixture": used_fixture,
        "external_model": not used_fixture,
        "device": str(next(resolved.parameters()).device),
        "h1_prefix_completed_recurrences": h1_prefix_boundary(resolved),
        "h2_prefix_completed_recurrences": h2_prefix_boundary(resolved),
        "measured_continuation_cost_ratios": {
            str(seq): {
                "h1": next(
                    c["continuation_cost_factor_vs_full"]
                    for c in cells
                    if c["sequence_length"] == seq and c["mode"] == "h1_continuation"
                ),
                "h2": next(
                    c["continuation_cost_factor_vs_full"]
                    for c in cells
                    if c["sequence_length"] == seq and c["mode"] == "h2_continuation"
                ),
            }
            for seq in sequence_lengths
        },
    }
