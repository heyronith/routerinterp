"""Full HellaSwag / paired ARC-Easy evaluation plans from pilot costs (T005-S2-F).

Scales measured T005-S2-E pilot wall time and ledger consume by forward counts.
Does **not** authorize sweeps; plans are prepare-only projections.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import ARC_EASY_N_FULL
from routerinterp.fidelity.hellaswag import HELLASWAG_N_FULL
from routerinterp.fidelity.l40s_plan import (
    PHASE2_CEILING_USD,
    arc_easy_pair_forward_count,
    hellaswag_forward_count,
)

PILOT_HS_N = 100
PILOT_ARC_N = 100
PILOT_HS_FORWARDS = hellaswag_forward_count(PILOT_HS_N)  # 400
PILOT_ARC_FORWARDS = int(arc_easy_pair_forward_count(PILOT_ARC_N))  # 800
PILOT_EVAL_FORWARDS = PILOT_HS_FORWARDS + PILOT_ARC_FORWARDS  # 1200


def _load_pilot_metrics() -> dict[str, Any]:
    root = repo_root() / "execution_records" / "t005s2e"
    summary = json.loads((root / "SUMMARY.json").read_text(encoding="utf-8"))
    watchdog = json.loads((root / "watchdog_stages.json").read_text(encoding="utf-8"))
    remote = next(
        s for s in watchdog["stages"] if s["stage"] == "remote_complete"
    )
    result = json.loads(
        (root / "t005s2d_behavioral_pilot_result.json").read_text(encoding="utf-8")
    )
    return {
        "summary": summary,
        "remote_elapsed_seconds": float(remote["elapsed_seconds"]),
        "ledger_consumed_usd": float(summary["authorization"]["ledger_consumed_usd"]),
        "estimated_cost_usd": float(result["estimated_cost_usd"]),
        "app_id": result["app_id"],
        "git_commit_sha": result["git_commit_sha"],
        "mean_choices_arc": float(
            result["result"]["benchmark_results"]["arc_easy"]["mean_choices_per_example"]
        ),
    }


def full_benchmark_evaluation_plans(
    *,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Prepare full HS and paired ARC-Easy plans from measured pilot costs."""
    _ = evidence_dir
    pilot = _load_pilot_metrics()
    wall = pilot["remote_elapsed_seconds"]
    ledger = pilot["ledger_consumed_usd"]
    # Attribute wall/ledger to eval forwards (conservative: ignore non-eval overhead
    # as free → overestimates unit cost slightly when scaling up).
    sec_per_forward = wall / float(PILOT_EVAL_FORWARDS)
    usd_per_forward = ledger / float(PILOT_EVAL_FORWARDS)

    def _stage(
        *,
        name: str,
        n_examples: int,
        n_forwards: float,
        kind: str,
    ) -> dict[str, Any]:
        projected_wall = float(n_forwards) * sec_per_forward
        projected_usd = float(n_forwards) * usd_per_forward
        return {
            "name": name,
            "kind": kind,
            "n_examples": n_examples,
            "n_full_forwards": float(n_forwards),
            "projected_remote_wall_seconds": projected_wall,
            "projected_ledger_usd": projected_usd,
            "within_phase2_ceiling_usd": projected_usd <= PHASE2_CEILING_USD + 1e-9,
            "authorized": False,
            "scaling": {
                "basis": "t005s2e_pilot_remote_complete_and_ledger",
                "pilot_eval_forwards": PILOT_EVAL_FORWARDS,
                "sec_per_forward": sec_per_forward,
                "usd_per_forward": usd_per_forward,
            },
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
    mean_choices = float(pilot["mean_choices_arc"])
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
    full_hs_usd = hellaswag["stages"][-1]["projected_ledger_usd"]
    full_arc_usd = arc["stages"][-1]["projected_ledger_usd"]
    return {
        "task_id": "T005-S2-F-EVAL-PLANS",
        "pilot": {
            "app_id": pilot["app_id"],
            "git_commit_sha": pilot["git_commit_sha"],
            "remote_elapsed_seconds": wall,
            "ledger_consumed_usd": ledger,
            "hs_forwards": PILOT_HS_FORWARDS,
            "arc_paired_forwards": PILOT_ARC_FORWARDS,
            "eval_forwards_total": PILOT_EVAL_FORWARDS,
            "evidence": "execution_records/t005s2e/",
        },
        "unit_costs": {
            "sec_per_full_forward": sec_per_forward,
            "usd_per_full_forward": usd_per_forward,
            "method": (
                "pilot_remote_complete_wall / (hs_forwards + arc_paired_forwards); "
                "same ratio for ledger consume"
            ),
        },
        "hellaswag": hellaswag,
        "arc_easy_paired": arc,
        "combined_full_projected_usd": full_hs_usd + full_arc_usd,
        "phase2_instrumentation_ceiling_usd": PHASE2_CEILING_USD,
        "authorized_for_sweeps": False,
        "prohibitions": [
            "no_full_benchmark_sweeps_in_t005_s2_f",
            "no_checkpoint_redownload",
            "no_T006",
        ],
        "ok": True,
    }
