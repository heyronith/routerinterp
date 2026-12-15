"""Predetermined engineering positive control for T008 (prepared in T007).

Independent of the sealed scientific dataset. Demonstrates that the
mediation / replay pipeline (B−C and D−A) can detect a deliberately induced
router-logit effect before interpreting scientific nulls.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.architecture.mapping import PRIMARY_ROUTING_MEASUREMENT_LAYERS
from routerinterp.runtime.huginn import HuginnMinimal

ENGINEERING_POSITIVE_CONTROL_ID = "T008-eng-router-logit-bias-v1"


def engineering_positive_control_spec(
    model: HuginnMinimal | None = None,
) -> dict[str, Any]:
    """Freeze the engineering control recipe (no execution in T007)."""
    dim = int(model.cfg.model_dim) if model is not None else 1536
    n_experts = int(model.cfg.num_experts) if model is not None else 25
    return {
        "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
        "task_ready_for": "T008",
        "executed_in_t007": False,
        "kind": "router_logit_bias",
        "description": (
            "Add a fixed bias to a chosen expert’s router logits inside the "
            "primary measurement window of the iteration after end-of-core "
            "intervention, inducing a detectable routing shift. Validate that "
            "B−C and D−A recover the engineered effect relative to matched "
            "controls before scientific interpretation."
        ),
        "site": {
            "end_of_core_physical_layer": 19,
            "measurement_layers": list(PRIMARY_ROUTING_MEASUREMENT_LAYERS),
            "apply_at": "recurrent_routers_in_measurement_window",
        },
        "parameters": {
            "target_expert_id": 0,
            "logit_bias": 5.0,
            "model_dim_reference": dim,
            "n_experts_reference": n_experts,
            "norm_matched_controls_required": True,
        },
        "detection_requirements": {
            "require_BC_detection": True,
            "require_DA_detection": True,
            "compare_against_matched_random_controls": True,
        },
        "independent_of_scientific_dataset": True,
        "ok": True,
    }


def engineering_representation_delta(
    model: HuginnMinimal,
    *,
    scale: float = 0.1,
    seed: int = 0,
) -> Tensor:
    """Simple nonzero end-of-core delta for fixture-level pipeline smoke tests.

    Not the T008 router-logit control itself — a cheap representation nudge so
    CPU tests can exercise B/C/D without implementing logit hooks yet.
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    delta = torch.randn(model.cfg.model_dim, generator=g)
    delta = delta / torch.linalg.vector_norm(delta) * scale
    return delta.to(next(model.parameters()).dtype)
