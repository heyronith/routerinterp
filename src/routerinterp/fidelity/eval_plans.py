"""Full HellaSwag / paired ARC-Easy evaluation plans (T005-S2-F-R1).

Uses measured S2-C full-forward runtime and committed resource pricing.
Separates fixed startup overhead from marginal inference cost. Does **not**
authorize sweeps.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import ARC_EASY_N_FULL
from routerinterp.fidelity.hellaswag import HELLASWAG_N_FULL
from routerinterp.fidelity.l40s_plan import (
    CPU_CORES,
    DEBUG_MULTIPLIER,
    MEMORY_GIB,
    PHASE2_CEILING_USD,
    STARTUP_SECONDS,
    arc_easy_pair_forward_count,
    hellaswag_forward_count,
)
from routerinterp.models.compute_cost import load_pricing

# Measured T005-S2-C primary full-forward wall (seq=256).
MEASURED_FULL_FORWARD_SECONDS = 0.16407684866666727
MEASURED_SEQ_LEN = 256
TIMING_SOURCE = "execution_records/t005s2c/cost_projections_recalibrated.json"


def _load_pilot_mean_choices() -> float:
    root = repo_root() / "execution_records" / "t005s2e"
    result = json.loads(
        (root / "t005s2d_behavioral_pilot_result.json").read_text(encoding="utf-8")
    )
    return float(
        result["result"]["benchmark_results"]["arc_easy"]["mean_choices_per_example"]
    )


def _package_costs(
    *,
    n_full_forwards: float,
    label: str,
    startup_seconds: float = STARTUP_SECONDS,
) -> dict[str, Any]:
    """Split fixed startup vs marginal inference using measured sec + pricing."""
    pricing = load_pricing()
    gpu_rate = float(pricing["gpu_usd_per_sec"]["L40S"])
    cpu_rate = float(pricing["cpu_usd_per_core_per_sec"])
    mem_rate = float(pricing["memory_usd_per_gib_per_sec"])

    marginal_gpu_s = float(n_full_forwards) * MEASURED_FULL_FORWARD_SECONDS
    startup_gpu_s = float(startup_seconds)
    total_gpu_s = marginal_gpu_s + startup_gpu_s

    marginal_gpu_usd = marginal_gpu_s * gpu_rate
    startup_gpu_usd = startup_gpu_s * gpu_rate
    # CPU/memory billed for the same wall as GPU (explicit assumption).
    marginal_cpu_usd = (CPU_CORES * marginal_gpu_s) * cpu_rate
    startup_cpu_usd = (CPU_CORES * startup_gpu_s) * cpu_rate
    marginal_mem_usd = (MEMORY_GIB * marginal_gpu_s) * mem_rate
    startup_mem_usd = (MEMORY_GIB * startup_gpu_s) * mem_rate

    marginal_subtotal = marginal_gpu_usd + marginal_cpu_usd + marginal_mem_usd
    startup_subtotal = startup_gpu_usd + startup_cpu_usd + startup_mem_usd
    subtotal = marginal_subtotal + startup_subtotal
    with_debug = subtotal * DEBUG_MULTIPLIER
    return {
        "label": label,
        "n_full_forwards": float(n_full_forwards),
        "sec_per_full_forward_b1_measured": MEASURED_FULL_FORWARD_SECONDS,
        "seq_len": MEASURED_SEQ_LEN,
        "timing_source": TIMING_SOURCE,
        "startup_seconds": startup_seconds,
        "debug_multiplier": DEBUG_MULTIPLIER,
        "gpu_usd_per_sec": gpu_rate,
        "fixed_startup": {
            "gpu_seconds": startup_gpu_s,
            "gpu_usd": startup_gpu_usd,
            "cpu_usd": startup_cpu_usd,
            "memory_usd": startup_mem_usd,
            "subtotal_usd": startup_subtotal,
            "with_debug_usd": startup_subtotal * DEBUG_MULTIPLIER,
        },
        "marginal_inference": {
            "gpu_seconds": marginal_gpu_s,
            "gpu_usd": marginal_gpu_usd,
            "cpu_usd": marginal_cpu_usd,
            "memory_usd": marginal_mem_usd,
            "subtotal_usd": marginal_subtotal,
            "with_debug_usd": marginal_subtotal * DEBUG_MULTIPLIER,
            "usd_per_forward_with_debug": (
                (marginal_subtotal * DEBUG_MULTIPLIER) / float(n_full_forwards)
                if n_full_forwards
                else 0.0
            ),
        },
        "estimate_usd_subtotal": subtotal,
        "estimate_usd_with_debug": with_debug,
        "gpu_seconds_total": total_gpu_s,
    }


def full_benchmark_evaluation_plans(
    *,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Prepare full HS and paired ARC-Easy plans with startup/marginal split."""
    _ = evidence_dir
    mean_choices = _load_pilot_mean_choices()

    def _stage(
        *,
        name: str,
        n_examples: int,
        n_forwards: float,
        kind: str,
    ) -> dict[str, Any]:
        costs = _package_costs(n_full_forwards=n_forwards, label=name)
        return {
            "name": name,
            "kind": kind,
            "n_examples": n_examples,
            "n_full_forwards": float(n_forwards),
            "costs": costs,
            "projected_ledger_usd": costs["estimate_usd_with_debug"],
            "projected_marginal_usd": costs["marginal_inference"]["with_debug_usd"],
            "projected_startup_usd": costs["fixed_startup"]["with_debug_usd"],
            "within_phase2_ceiling_usd": (
                costs["estimate_usd_with_debug"] <= PHASE2_CEILING_USD + 1e-9
            ),
            "authorized": False,
        }

    hellaswag = {
        "task": "hellaswag",
        "split": "validation",
        "metric": "acc",
        "max_text_len": 256,
        "n_full": HELLASWAG_N_FULL,
        "stages": [
            _stage(
                name="hellaswag_n100_reference",
                n_examples=100,
                n_forwards=hellaswag_forward_count(100),
                kind="subset_reference",
            ),
            _stage(
                name="hellaswag_n1000",
                n_examples=1000,
                n_forwards=hellaswag_forward_count(1000),
                kind="subset",
            ),
            _stage(
                name="hellaswag_full",
                n_examples=HELLASWAG_N_FULL,
                n_forwards=hellaswag_forward_count(HELLASWAG_N_FULL),
                kind="full",
            ),
        ],
    }
    arc = {
        "task": "arc_easy_paired_frozen",
        "split": "test",
        "metric": "acc_delta_vs_baseline",
        "max_text_len": 512,
        "n_full": ARC_EASY_N_FULL,
        "mean_choices_per_example_pilot": mean_choices,
        "stages": [
            _stage(
                name="arc_easy_paired_n100_reference",
                n_examples=100,
                n_forwards=arc_easy_pair_forward_count(100, mean_choices=mean_choices),
                kind="subset_reference",
            ),
            _stage(
                name="arc_easy_paired_full",
                n_examples=ARC_EASY_N_FULL,
                n_forwards=arc_easy_pair_forward_count(
                    ARC_EASY_N_FULL, mean_choices=mean_choices
                ),
                kind="full",
            ),
        ],
    }
    full_hs = hellaswag["stages"][-1]["projected_ledger_usd"]
    full_arc = arc["stages"][-1]["projected_ledger_usd"]
    return {
        "task_id": "T005-S2-F-R1-EVAL-PLANS",
        "method": {
            "measured_full_forward_seconds": MEASURED_FULL_FORWARD_SECONDS,
            "seq_len": MEASURED_SEQ_LEN,
            "timing_source": TIMING_SOURCE,
            "pricing_source": "configs/compute.toml",
            "startup_separated_from_marginal": True,
            "startup_seconds": STARTUP_SECONDS,
            "debug_multiplier": DEBUG_MULTIPLIER,
            "rejected_method": (
                "Do not amortize pilot remote_complete wall across forwards "
                "(mixes startup/load/cache EQ into per-forward unit cost)"
            ),
        },
        "hellaswag": hellaswag,
        "arc_easy_paired": arc,
        "combined_full_projected_usd": full_hs + full_arc,
        "combined_full_marginal_usd": (
            hellaswag["stages"][-1]["projected_marginal_usd"]
            + arc["stages"][-1]["projected_marginal_usd"]
        ),
        "combined_full_startup_usd": (
            hellaswag["stages"][-1]["projected_startup_usd"]
            + arc["stages"][-1]["projected_startup_usd"]
        ),
        "phase2_instrumentation_ceiling_usd": PHASE2_CEILING_USD,
        "authorized_for_sweeps": False,
        "prohibitions": [
            "no_full_benchmark_sweeps_in_t005_s2_f_r1",
            "no_checkpoint_redownload",
            "no_T006",
        ],
        "ok": True,
    }
