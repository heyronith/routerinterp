"""Throughput benchmark preparation for seq lengths 32 / 128 / 256.

Covers full forwards and cached continuations. Preparation only — no GPU spend.
"""

from __future__ import annotations

from typing import Any

# Measured B=1 smoke forward (~8 tokens) on L40S during T005-S1.
S1_SMOKE_FORWARD_SECONDS = 0.7572302450000024
S1_SMOKE_TOKENS = 8

SEQUENCE_LENGTHS: tuple[int, ...] = (32, 128, 256)


def throughput_benchmark_protocol() -> dict[str, Any]:
    """Return the locked throughput benchmark matrix (not executed)."""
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
                        "mode": "cached_continuation",
                        "description": (
                            "Cached continuation at the same sequence length "
                            "(prefix cache held; measure continuation wall time)"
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
        "task_id": "T005-S2-A-THR",
        "gpu": "L40S",
        "dtype": "bfloat16",
        "batch_size": 1,
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "matrix": matrix,
        "repeats_per_cell": 3,
        "warmup_runs": 1,
        "calibration_from_s1_smoke": {
            "forward_seconds": S1_SMOKE_FORWARD_SECONDS,
            "tokens": S1_SMOKE_TOKENS,
            "note": (
                "Conservative planning scales from the measured S1 smoke "
                "forward; replace with measured cells after authorized runs"
            ),
        },
        "outputs_required": [
            "per_cell mean/std wall seconds",
            "tokens_per_s",
            "peak_gpu_memory_bytes",
            "continuation_cost_factor at each seq length",
        ],
        "executed": False,
    }


def conservative_sec_per_full_forward(seq_len: int) -> float:
    """Conservative L40S full-forward seconds estimate from S1 smoke.

    Linear token scaling with a 1.5× safety factor. Planning only.
    """
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    base = S1_SMOKE_FORWARD_SECONDS * (seq_len / float(S1_SMOKE_TOKENS))
    return float(base * 1.5)
