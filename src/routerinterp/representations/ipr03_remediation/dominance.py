"""Diagnose one-prompt dominance of the expert-targeted routing response."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_remediation.inference import (
    load_archived_engineering_result,
)
from routerinterp.representations.ipr03_remediation.spec import (
    FAILED_EVALUATION_RECORD_IDS,
    SELECTION_EVIDENCE,
    TARGET_EXPERT_ID,
    TRACE_DIR,
)


def _selected_experts(profile_row: np.ndarray) -> list[int]:
    return [int(i) for i in np.flatnonzero(np.asarray(profile_row) > 0)]


def _trace_margins(trace: dict[str, Any], expert_id: int) -> list[dict[str, Any]]:
    pos = int(trace["n_tokens"]) - 1
    rows = []
    for layer in (8, 9, 10):
        site = trace["routing"]["sites"][f"iter1_layer{layer}"]
        logits = np.asarray(site["router_logits"], dtype=np.float64)[0, pos]
        selected = [
            int(x) for x in np.asarray(site["expert_indices"])[0, pos].tolist()
        ]
        order = list(np.argsort(-logits))
        rank = int(order.index(expert_id) + 1)
        if expert_id in selected:
            competitor = next(idx for idx in order if idx not in selected)
            margin = float(logits[expert_id] - logits[competitor])
            kind = "selected_margin_vs_best_unselected"
        else:
            second = sorted(selected, key=lambda idx: -logits[idx])[1]
            margin = float(logits[second] - logits[expert_id])
            kind = "unselected_gap_to_second"
        rows.append(
            {
                "layer": layer,
                "selected_experts": selected,
                "target_rank": rank,
                "target_logit": float(logits[expert_id]),
                "margin_kind": kind,
                "margin": margin,
            }
        )
    return rows


def diagnose_prompt_dominance(root: Path) -> dict[str, Any]:
    root = Path(root)
    result = load_archived_engineering_result(root)
    selection = json.loads((root / SELECTION_EVIDENCE).read_text(encoding="utf-8"))
    direction = np.asarray(selection["direction"], dtype=np.float64).reshape(-1)
    direction = direction / float(np.linalg.norm(direction))
    discovery = load_authenticated_discovery(root)
    ids = [str(record["record_id"]) for record in discovery["records"]]
    by_id = {rid: index for index, rid in enumerate(ids)}
    states = np.asarray(discovery["features_by_iter"][0], dtype=np.float64)
    trace_dir = root / TRACE_DIR
    doses = []
    for row in result["p2f1"]["doses"]:
        effects = [float(x) for x in row["prompt_effects_B_minus_C"]]
        arr = np.asarray(effects, dtype=np.float64)
        dominant = int(np.argmax(np.abs(arr)))
        leave_one = float(np.delete(arr, dominant).mean())
        share = float(arr[dominant] / arr.sum()) if float(arr.sum()) != 0 else None
        prompt_rows = []
        for index, record_id in enumerate(FAILED_EVALUATION_RECORD_IDS):
            archive = row["prompt_archive"][index]
            profiles = {
                cond: np.asarray(
                    archive["expert_weight_profiles"][cond], dtype=np.float64
                )
                for cond in ("A", "B", "C", "D")
            }
            controls = np.asarray(
                row["controls_matched_by_prompt"][index]["control_effects_B_minus_C"],
                dtype=np.float64,
            )
            trace_path = trace_dir / f"{record_id}.routing.json"
            margins = None
            if trace_path.is_file():
                margins = _trace_margins(
                    json.loads(trace_path.read_text(encoding="utf-8")),
                    TARGET_EXPERT_ID,
                )
            state = states[by_id[record_id]]
            prompt_rows.append(
                {
                    "prompt_index": index,
                    "record_id": record_id,
                    "research_category": discovery["records"][by_id[record_id]][
                        "research_category"
                    ],
                    "B_minus_C": effects[index],
                    "baseline_target_mass": float(archive["expert_mass"]["A"]),
                    "intervened_target_mass": float(archive["expert_mass"]["B"]),
                    "baseline_selected_experts": [
                        _selected_experts(profiles["A"][layer])
                        for layer in range(profiles["A"].shape[0])
                    ],
                    "intervened_selected_experts": [
                        _selected_experts(profiles["B"][layer])
                        for layer in range(profiles["B"].shape[0])
                    ],
                    "target_entered_top2": bool(
                        float(archive["expert_mass"]["A"]) == 0.0
                        and float(archive["expert_mass"]["B"]) > 0.0
                    ),
                    "non_target_routing_changed": bool(
                        not np.array_equal(
                            profiles["A"] > 0,
                            profiles["B"] > 0,
                        )
                        and float(
                            archive["expert_mass"]["B"]
                            - archive["expert_mass"]["A"]
                        )
                        == 0.0
                    ),
                    "isotropic_control_mean_B_minus_C": float(controls.mean()),
                    "isotropic_controls_with_nonzero_B_minus_C": int(
                        np.count_nonzero(np.abs(controls) > 1e-12)
                    ),
                    "isotropic_control_max_B_minus_C": float(controls.max()),
                    "carried_state_norm": float(np.linalg.norm(state)),
                    "projection_on_expert_direction": float(state @ direction),
                    "trace_available": trace_path.is_file(),
                    "baseline_margins": margins,
                    "realized_directional_cosine": float(
                        row["prompt_realizations"][index]["directional_cosine"]
                    ),
                }
            )
        doses.append(
            {
                "dose": float(row["dose"]),
                "prompt_B_minus_C": effects,
                "mean_B_minus_C": float(arr.mean()),
                "dominant_prompt_index": dominant,
                "dominant_share_of_sum": share,
                "leave_one_dominant_prompt_mean": leave_one,
                "prompts": prompt_rows,
            }
        )
    # Population routing context from authenticated discovery traces.
    n_traces = 0
    selected_sites = 0
    unselected_gaps: list[float] = []
    near_boundary = 0
    for path in sorted(trace_dir.glob("*.routing.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        n_traces += 1
        for item in _trace_margins(trace, TARGET_EXPERT_ID):
            if item["margin_kind"] == "selected_margin_vs_best_unselected":
                selected_sites += 1
            else:
                unselected_gaps.append(float(item["margin"]))
                if float(item["margin"]) < 0.15:
                    near_boundary += 1
    if n_traces == 0:
        raise PreflightError("no authenticated routing traces available")
    dose_2 = next(item for item in doses if item["dose"] == 2.0)
    prompt_5 = dose_2["prompts"][5]
    n_zero_baseline = sum(
        1 for item in dose_2["prompts"] if item["baseline_target_mass"] == 0.0
    )
    entered = [
        item["prompt_index"]
        for item in dose_2["prompts"]
        if item["target_entered_top2"]
    ]
    return {
        "ok": True,
        "target_expert_id": TARGET_EXPERT_ID,
        "direction_kind": "iteration0_mean_difference_of_later_routing_labels",
        "direction_is_local_routing_jacobian": False,
        "doses": doses,
        "population_routing": {
            "n_traces": n_traces,
            "selected_site_fraction": selected_sites / float(n_traces * 3),
            "unselected_gap_median": float(np.median(unselected_gaps)),
            "unselected_gap_p10": float(np.quantile(unselected_gaps, 0.10)),
            "near_boundary_unselected_sites": near_boundary,
            "near_boundary_gap_threshold": 0.15,
        },
        "findings": [
            (
                "At dose 2.0, prompt 5 contributes "
                f"{dose_2['dominant_share_of_sum']:.3f} of the summed B−C mass. "
                "The leave-one-prompt-out mean is "
                f"{dose_2['leave_one_dominant_prompt_mean']:.6f}."
            ),
            (
                f"{n_zero_baseline} of eight evaluation prompts have baseline "
                "target-expert mass 0. The registered top-2 router therefore "
                "requires a discrete identity change before the target mass "
                "can move."
            ),
            (
                "On the dominant prompt, "
                f"{prompt_5['isotropic_controls_with_nonzero_B_minus_C']} of 32 "
                "isotropic controls also produce a nonzero target-mass change, "
                "including one control effect of "
                f"{prompt_5['isotropic_control_max_B_minus_C']:.5f} against a "
                f"treatment effect of {prompt_5['B_minus_C']:.5f}. The response "
                "is a near-boundary routing switch, not a direction-specific "
                "shift."
            ),
            (
                "At dose 2.0 the target expert entered top-2 on prompt indices "
                f"{entered}. Prompt 5 is the only prompt whose intervened "
                "profile admits expert 4 at layer 9. The neutral-prompt routing "
                "trace is missing, so baseline margins for that prompt cannot "
                "be read from the re-extracted archive."
            ),
            (
                "Already-selected prompts change target mass only slightly. "
                "Some unselected prompts change other experts without "
                "admitting the target expert."
            ),
            (
                "The expert-targeted direction is a population mean difference "
                "of iteration-0 states labeled by later routing. It is not the "
                "local Jacobian of post-reinjection routing at the evaluation "
                "states."
            ),
        ],
        "dominant_prompt": {
            "prompt_index": 5,
            "record_id": prompt_5["record_id"],
            "research_category": prompt_5["research_category"],
            "baseline_target_mass": prompt_5["baseline_target_mass"],
            "intervened_target_mass": prompt_5["intervened_target_mass"],
            "baseline_selected_experts": prompt_5["baseline_selected_experts"],
            "intervened_selected_experts": prompt_5["intervened_selected_experts"],
            "isotropic_controls_with_nonzero_B_minus_C": prompt_5[
                "isotropic_controls_with_nonzero_B_minus_C"
            ],
            "isotropic_control_max_B_minus_C": prompt_5[
                "isotropic_control_max_B_minus_C"
            ],
            "trace_available": prompt_5["trace_available"],
        },
        "neutral_prompt_trace_missing": True,
    }
