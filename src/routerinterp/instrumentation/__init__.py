"""Causal instrumentation (T007 / T007-R1): hooks, interventions, A–D conditions."""

from routerinterp.instrumentation.conditions import (
    CausalCondition,
    ClampMode,
    clamp_to_self_identity,
    replay_to_self_identity,
    run_causal_condition,
    run_causal_pack,
)
from routerinterp.instrumentation.geometry import (
    assert_pretrained_execution_gates,
)
from routerinterp.instrumentation.hooks import (
    InstrumentationRecord,
    assert_complete_measurement_records,
)
from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
    T008_ACCEPTANCE_CRITERIA,
    engineering_positive_control_spec,
    run_engineering_positive_control,
)
from routerinterp.instrumentation.routing_override import RoutingOverrideError

__all__ = [
    "ENGINEERING_POSITIVE_CONTROL_ID",
    "CausalCondition",
    "ClampMode",
    "InstrumentationRecord",
    "RoutingOverrideError",
    "T008_ACCEPTANCE_CRITERIA",
    "assert_complete_measurement_records",
    "assert_pretrained_execution_gates",
    "clamp_to_self_identity",
    "engineering_positive_control_spec",
    "replay_to_self_identity",
    "run_causal_condition",
    "run_causal_pack",
    "run_engineering_positive_control",
]
