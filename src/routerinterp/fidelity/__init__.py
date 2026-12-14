"""Pretrained fidelity preparation (T005-S2-A).

Preparation only: protocols, thresholds, plans, and independent reference
paths. Does not download datasets, contact sealed tests, or spend GPU budget.
"""

from __future__ import annotations

from routerinterp.fidelity.frozen_expert import frozen_expert_arc_easy_protocol
from routerinterp.fidelity.hellaswag import hellaswag_native_protocol
from routerinterp.fidelity.l40s_plan import staged_l40s_fidelity_plan
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.throughput import throughput_benchmark_protocol
from routerinterp.fidelity.xllm_reference import independent_xllm_reference_path

__all__ = [
    "fidelity_acceptance_thresholds",
    "frozen_expert_arc_easy_protocol",
    "hellaswag_native_protocol",
    "independent_xllm_reference_path",
    "staged_l40s_fidelity_plan",
    "throughput_benchmark_protocol",
]
