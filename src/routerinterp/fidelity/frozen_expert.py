"""Appendix C frozen-expert intervention preparation (T005-S2-A).

Prepares reproduction of the published frozen-expert protocol on ARC-Easy.
Does not download ARC-Easy or run interventions.
"""

from __future__ import annotations

from typing import Any

from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.schedule import build_huginn_execution_schedule

XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
PAPER_APPENDIX = "Appendix C (arXiv 2610.23036)"
HUGINN_LOOP_TIMES = 8
HUGINN_RECURRENT_PHYSICAL_LAYERS: tuple[int, ...] = tuple(range(8, 20))

# Paper MC suite; S2-A prepares ARC-Easy first as the primary reproduction target.
MC_SUITE: tuple[str, ...] = (
    "arc_easy",
    "arc_challenge",
    "boolq",
    "copa",
    "piqa",
    "mmlu",
)


def frozen_expert_arc_easy_protocol() -> dict[str, Any]:
    """Return the frozen-identity expert intervention protocol (prep only)."""
    pins = load_huginn_pins()
    schedule = build_huginn_execution_schedule(loop_times=HUGINN_LOOP_TIMES)
    recurrent = list(HUGINN_RECURRENT_PHYSICAL_LAYERS)
    return {
        "task_id": "T005-S2-A-B2",
        "protocol": "appendix_c_frozen_expert_identities",
        "paper_reference": PAPER_APPENDIX,
        "xllm_commit": XLLM_COMMIT,
        "primary_benchmark": "arc_easy",
        "mc_suite": list(MC_SUITE),
        "loop_times": HUGINN_LOOP_TIMES,
        "schedule_length": len(schedule),
        "recurrent_physical_layers": recurrent,
        "intervention": {
            "iteration_1": (
                "Run natural top-2 routing; record expert *identities* "
                "(indices) per recurrent layer application"
            ),
            "iterations_2_through_8": (
                "Reuse iteration-1 expert identities; recompute sigmoid "
                "scores from the *current* hidden state for those fixed "
                "indices; renormalize the top-2 scores"
            ),
            "do_not": [
                "Freeze scores from iteration 1",
                "Resample identities each iteration",
                "Change tokenizer / template",
            ],
        },
        "comparison": {
            "baseline": "natural top-2 each iteration (no freeze)",
            "treatment": "frozen identities + recomputed/renormalized scores",
            "metric": "accuracy",
            "acceptance": (
                "Reproduce published Appendix C directional/effect pattern "
                "on ARC-Easy within locked absolute tolerance after runtime "
                "numerical lock; exact published deltas locked before execution"
            ),
        },
        "probe_diagnostics": {
            "optional": True,
            "n_inputs": 48,
            "note": "Probe set optional; primary gate is ARC-Easy accuracy delta",
        },
        "model_pins": {
            "hub_id": pins.hub_id,
            "hub_revision": pins.hub_revision,
            "manifest_sha256": pins.manifest_sha256,
        },
        "gpu": "L40S",
        "dtype": "bfloat16",
        "batch_size": 1,
        "stages": ["protocol_lock", "subset_smoke", "full_arc_easy"],
        "executed": False,
        "dataset_downloaded": False,
        "sealed_test_access": False,
    }
