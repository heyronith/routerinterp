"""Pretrained fidelity evaluation pipeline (T005-S2-B through S2-D).

Executable HellaSwag / ARC-Easy frozen-expert scoring, locked targets,
independent reference path, throughput measurement, calibration readiness,
and behavioral-pilot preparation. Does not download datasets or spend GPU
budget without separate authorization.
"""

from __future__ import annotations

from routerinterp.fidelity.calibration import calibration_readiness_report
from routerinterp.fidelity.frozen_expert import (
    evaluate_arc_easy_frozen_delta,
    frozen_expert_arc_easy_protocol,
)
from routerinterp.fidelity.hellaswag import (
    evaluate_hellaswag,
    hellaswag_native_protocol,
)
from routerinterp.fidelity.l40s_plan import (
    calibration_only_l40s_plan,
    staged_l40s_fidelity_plan,
)
from routerinterp.fidelity.pilot import behavioral_pilot_readiness_report
from routerinterp.fidelity.targets import locked_behavioral_targets
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.throughput import (
    measure_throughput_matrix,
    throughput_benchmark_protocol,
)
from routerinterp.fidelity.xllm_reference import independent_xllm_reference_path

__all__ = [
    "behavioral_pilot_readiness_report",
    "calibration_only_l40s_plan",
    "calibration_readiness_report",
    "evaluate_arc_easy_frozen_delta",
    "evaluate_hellaswag",
    "fidelity_acceptance_thresholds",
    "frozen_expert_arc_easy_protocol",
    "hellaswag_native_protocol",
    "independent_xllm_reference_path",
    "locked_behavioral_targets",
    "measure_throughput_matrix",
    "staged_l40s_fidelity_plan",
    "throughput_benchmark_protocol",
]
