"""Regenerate P2-F1 inference from archived measurements."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.engineering_model import (
    paired_prompt_comparison,
    student_t_interval,
)
from routerinterp.representations.ipr03_remediation.spec import (
    ORIGINAL_ENGINEERING_RESULT,
    ORIGINAL_ENGINEERING_RESULT_SHA256,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_archived_engineering_result(root: Path) -> dict[str, Any]:
    path = Path(root) / ORIGINAL_ENGINEERING_RESULT
    digest = sha256_file(path)
    if digest != ORIGINAL_ENGINEERING_RESULT_SHA256:
        raise PreflightError(
            "archived engineering result hash mismatch: "
            f"{digest} != {ORIGINAL_ENGINEERING_RESULT_SHA256}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def regenerate_p2f1_inference(result: dict[str, Any]) -> dict[str, Any]:
    """Recompute prompt-clustered Student-t intervals from archived masses."""
    doses = []
    for row in result["p2f1"]["doses"]:
        masses = list(row.get("prompt_expert_mass") or [])
        b_minus_c = [float(item["B"] - item["C"]) for item in masses]
        d_minus_a = [float(item["D"] - item["A"]) for item in masses]
        interaction = [
            bc - da for bc, da in zip(b_minus_c, d_minus_a, strict=True)
        ]
        survival = [
            float((item or {}).get("survival_ratio"))
            for item in row.get("prompt_reinjection") or []
        ]
        matches = list(row.get("controls_matched_by_prompt") or [])
        control_effects = [
            list(item.get("control_effects_B_minus_C") or []) for item in matches
        ]
        archived_paired = dict(row.get("paired_prompt_comparison") or {})
        regenerated_paired = paired_prompt_comparison(b_minus_c, control_effects)
        archived_half_width = None
        if archived_paired.get("ci95") and archived_paired.get("standard_error"):
            archived_half_width = 0.5 * (
                float(archived_paired["ci95"][1]) - float(archived_paired["ci95"][0])
            )
        archived_used_normal = False
        if archived_half_width is not None:
            se = float(archived_paired["standard_error"])
            archived_used_normal = abs(archived_half_width - 1.96 * se) < 1e-12
        doses.append(
            {
                "dose": float(row["dose"]),
                "n_prompts": len(masses),
                "B_minus_C": student_t_interval(b_minus_c),
                "D_minus_A": student_t_interval(d_minus_a),
                "interaction": student_t_interval(interaction),
                "reinjection_survival": student_t_interval(survival),
                "paired_treatment_minus_isotropic": regenerated_paired,
                "archived_paired_prompt_comparison": {
                    "ci95": archived_paired.get("ci95"),
                    "two_sided_p": archived_paired.get("two_sided_p"),
                    "standard_error": archived_paired.get("standard_error"),
                    "mean_paired_difference": archived_paired.get(
                        "mean_paired_difference"
                    ),
                    "used_normal_1_96_fallback": archived_used_normal,
                },
                "measurements_unchanged": True,
            }
        )
    return {
        "ok": True,
        "source": ORIGINAL_ENGINEERING_RESULT,
        "source_sha256": ORIGINAL_ENGINEERING_RESULT_SHA256,
        "defect": (
            "paired_prompt_comparison replaced the Student-t critical value "
            "with 1.96 whenever SciPy was unavailable, and left two_sided_p "
            "unset. CI and the production GPU image do not install SciPy."
        ),
        "correction": (
            "Intervals and p-values now use the Student-t distribution for "
            "n-1 degrees of freedom, including the no-SciPy fallback."
        ),
        "recomputed_statistical_units": False,
        "gpu_forwards_repeated": False,
        "doses": doses,
        "original_negative_results_preserved": True,
    }
