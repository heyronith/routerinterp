"""Estimand-linked dominance gate for the prospective evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prospective.spec import (
    MIN_SUPPORTING_PROMPTS,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    student_t_interval,
)


def leave_one_prompt_out_lower_bounds(differences: list[float]) -> list[float]:
    if len(differences) < 3:
        raise PreflightError(
            "leave-one-prompt-out intervals require at least three prompts"
        )
    lowers = []
    arr = np.asarray(differences, dtype=np.float64)
    for index in range(len(arr)):
        interval = student_t_interval(np.delete(arr, index))
        lowers.append(float(interval["ci95"][0]))
    return lowers


def evaluate_dominance_gate(
    *,
    treatment_effects: list[float],
    paired_differences: list[float],
    min_supporting_prompts: int = MIN_SUPPORTING_PROMPTS,
) -> dict[str, Any]:
    if len(treatment_effects) != len(paired_differences):
        raise PreflightError("dominance gate requires one paired difference per prompt")
    lowers = leave_one_prompt_out_lower_bounds(paired_differences)
    loo_ok = all(value > 0.0 for value in lowers)
    supporting = [
        index
        for index, (effect, paired) in enumerate(
            zip(treatment_effects, paired_differences, strict=True)
        )
        if float(effect) > 0.0 and float(paired) > 0.0
    ]
    support_ok = len(supporting) >= int(min_supporting_prompts)
    return {
        "ok": bool(loo_ok and support_ok),
        "rule": (
            "The paired Student-t 95% lower confidence bound remains positive "
            "after excluding any single evaluation prompt, and at least six "
            "distinct prompts exhibit both positive treatment B-C and positive "
            "treatment-minus-mean-control paired differences."
        ),
        "leave_one_prompt_out_lower_bounds": lowers,
        "leave_one_prompt_out_lower_bound_positive": loo_ok,
        "min_leave_one_prompt_out_lower_bound": min(lowers) if lowers else None,
        "n_supporting_prompts": len(supporting),
        "supporting_prompt_indices": supporting,
        "min_supporting_prompts": int(min_supporting_prompts),
        "supporting_prompt_requirement_met": support_ok,
        "half_nonzero_requirement_removed": True,
    }
