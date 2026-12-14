"""Synchronized throughput measurements for seq 32 / 128 / 256 (T005-S2-B).

Separately measures full forwards, H1 continuations, and H2 continuations.
CPU-safe local measurement uses tiny fixtures; L40S calibration is a separately
authorized paid run.
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Literal

import torch

from routerinterp.runtime.fixtures import build_tiny_huginn

# Measured B=1 smoke forward (~8 tokens) on L40S during T005-S1.
S1_SMOKE_FORWARD_SECONDS = 0.7572302450000024
S1_SMOKE_TOKENS = 8

SEQUENCE_LENGTHS: tuple[int, ...] = (32, 128, 256)
ModeName = Literal["full_forward", "h1_continuation", "h2_continuation"]
MODES: tuple[ModeName, ...] = (
    "full_forward",
    "h1_continuation",
    "h2_continuation",
)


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
                        ],
                    },
                    {
                        "mode": "h1_continuation",
                        "description": (
                            "H1 three-layer measurement window from prefix cache "
                            "(kind=h1_three_layer); separate from H2"
                        ),
                        "measure": [
                            "wall_seconds",
                            "tokens_per_s",
                            "peak_gpu_memory_bytes",
                            "continuation_cost_factor_vs_full",
                        ],
                    },
                    {
                        "mode": "h2_continuation",
                        "description": (
                            "H2 full-tail continuation from prefix cache "
                            "(kind=h2_full_tail); separate from H1"
                        ),
                        "measure": [
                            "wall_seconds",
                            "tokens_per_s",
                            "peak_gpu_memory_bytes",
                            "continuation_cost_factor_vs_full",
                        ],
                    },
                ],
            }
        )
    return {
        "task_id": "T005-S2-B-THR",
        "gpu": "L40S",
        "dtype": "bfloat16",
        "batch_size": 1,
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "modes": list(MODES),
        "matrix": matrix,
        "repeats_per_cell": 3,
        "warmup_runs": 1,
        "synchronized": True,
        "h1_h2_measured_separately": True,
        "calibration_from_s1_smoke": {
            "forward_seconds": S1_SMOKE_FORWARD_SECONDS,
            "tokens": S1_SMOKE_TOKENS,
            "note": (
                "Planning scales from the measured S1 smoke forward with "
                "explicit assumptions; no unsupported per-seq timing caps. "
                "Replace with measured cells after authorized calibration."
            ),
        },
        "outputs_required": [
            "per_cell mean/std wall seconds for full / H1 / H2",
            "tokens_per_s",
            "peak_gpu_memory_bytes when CUDA available",
            "H1 and H2 continuation_cost_factor vs full at each seq length",
        ],
        "executed": False,
    }


def smoke_linear_sec_per_full_forward(seq_len: int) -> float:
    """Uncapped smoke-linear L40S full-forward seconds (explicit assumption).

    Assumes wall time scales linearly with sequence length from the measured
    S1 smoke (8 tokens → ``S1_SMOKE_FORWARD_SECONDS``). No safety factor and
    no artificial per-length caps.
    """
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    return float(S1_SMOKE_FORWARD_SECONDS * (seq_len / float(S1_SMOKE_TOKENS)))


def conservative_sec_per_full_forward(seq_len: int) -> float:
    """Conservative planning estimate: smoke-linear × 1.25 safety factor.

    No per-sequence timing caps (removed in T005-S2-B as unsupported).
    """
    return float(smoke_linear_sec_per_full_forward(seq_len) * 1.25)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_memory_bytes() -> int | None:
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated())


@torch.inference_mode()
def measure_throughput_cell(
    *,
    seq_len: int,
    mode: ModeName,
    repeats: int = 3,
    warmup: int = 1,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Measure one (seq_len, mode) cell with synchronized wall timing."""
    if seq_len not in SEQUENCE_LENGTHS and seq_len < 1:
        raise ValueError(f"invalid seq_len {seq_len}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    model = build_tiny_huginn(seed=seed, device=device)
    tokens = torch.randint(
        0,
        model.cfg.vocab_size,
        (1, seq_len),
        device=device,
    )

    def _once() -> None:
        if mode == "full_forward":
            model(tokens)
            return
        kind = "h1_three_layer" if mode == "h1_continuation" else "h2_full_tail"
        if mode == "h1_continuation":
            completed = 0
        else:
            completed = max(model.cfg.loop_times // 2, 0)
        cache = model.build_prefix_cache(
            tokens, kind=kind, completed_recurrences=completed
        )
        model.continue_from_cache(cache)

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

    mean = statistics.fmean(times)
    std = statistics.pstdev(times) if len(times) > 1 else 0.0
    return {
        "sequence_length": seq_len,
        "mode": mode,
        "repeats": repeats,
        "warmup": warmup,
        "wall_seconds_mean": mean,
        "wall_seconds_std": std,
        "wall_seconds_samples": times,
        "tokens_per_s": float(seq_len) / mean if mean > 0 else 0.0,
        "peak_gpu_memory_bytes": _peak_memory_bytes(),
        "device": str(device),
    }


@torch.inference_mode()
def measure_throughput_matrix(
    *,
    sequence_lengths: tuple[int, ...] = SEQUENCE_LENGTHS,
    repeats: int = 3,
    warmup: int = 1,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Synchronized matrix: each seq length measures full, H1, and H2."""
    cells: list[dict[str, Any]] = []
    for seq in sequence_lengths:
        per_mode: dict[str, dict[str, Any]] = {}
        for mode in MODES:
            cell = measure_throughput_cell(
                seq_len=seq,
                mode=mode,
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
            factor = cont / full if full > 0 else None
            # Annotate the already-appended cell.
            for cell in cells:
                if cell["sequence_length"] == seq and cell["mode"] == mode:
                    cell["continuation_cost_factor_vs_full"] = factor
    return {
        "task_id": "T005-S2-B-THR-MEASURE",
        "synchronized": True,
        "sequence_lengths": list(sequence_lengths),
        "modes": list(MODES),
        "cells": cells,
        "executed": True,
        "device": str(device),
    }
