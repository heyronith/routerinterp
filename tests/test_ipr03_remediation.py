"""IPR-03 positive-control and precision remediation tests."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prelaunch.spec import ENGINEERING_DOSE_GRID
from routerinterp.representations.ipr03_r4.engineering_model import (
    paired_prompt_comparison,
    student_t_critical,
    student_t_interval,
    student_t_two_sided_p,
)
from routerinterp.representations.ipr03_remediation.design import (
    _take_prompts,
    experimental_design,
    reserve_prompt_partitions,
)
from routerinterp.representations.ipr03_remediation.inference import (
    load_archived_engineering_result,
    regenerate_p2f1_inference,
    sha256_file,
)
from routerinterp.representations.ipr03_remediation.jacobian import (
    construct_routing_jacobian_direction,
    finite_difference_directional_derivative,
    prompt_routing_jacobian,
)
from routerinterp.representations.ipr03_remediation.magnitudes import (
    authenticate_failed_evaluation_states,
)
from routerinterp.representations.ipr03_remediation.precision import (
    compare_site_fidelity,
    realized_fp32_perturbation,
)
from routerinterp.representations.ipr03_remediation.spec import (
    FAILED_EVALUATION_RECORD_IDS,
    ORIGINAL_ENGINEERING_RESULT,
    ORIGINAL_ENGINEERING_RESULT_SHA256,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn

ROOT = repo_root()
ARTIFACTS = ROOT / OUTPUT_DIR


def test_student_t_fallback_is_not_normal_1_96() -> None:
    assert student_t_critical(8) == pytest.approx(2.3646242515927844)
    interval = student_t_interval([0.0, 0.1, -0.05, 0.02, 0.03, 0.01, -0.02, 0.04])
    half = 0.5 * (interval["ci95"][1] - interval["ci95"][0])
    expected_half = interval["critical_value"] * interval["standard_error"]
    assert half == pytest.approx(expected_half)
    assert interval["critical_value"] != pytest.approx(1.96)
    paired = paired_prompt_comparison(
        [0.0, 0.0013, 0.0, 0.0, 0.0, 0.1400, 0.0013, 0.0007],
        [[0.0] * 4 for _ in range(8)],
    )
    paired_half = 0.5 * (paired["ci95"][1] - paired["ci95"][0])
    assert paired["critical_value"] == pytest.approx(2.3646242515927844)
    assert paired_half == pytest.approx(
        paired["critical_value"] * paired["standard_error"]
    )
    assert paired["two_sided_p"] is not None
    assert 0.0 <= float(paired["two_sided_p"]) <= 1.0
    incomplete = paired_prompt_comparison([0.1], [[0.0, 0.0]])
    assert incomplete["ci_method"] == "incomplete_prompt_set"
    assert incomplete["n_prompts"] == 1


def test_student_t_p_value_matches_critical_tail() -> None:
    p_value = student_t_two_sided_p(2.3646242515927844, 7)
    assert p_value == pytest.approx(0.05, abs=1e-6)
    with pytest.raises(PreflightError, match="at least two observations"):
        student_t_critical(1)


def test_regenerated_p2f1_remains_negative() -> None:
    path = ROOT / ORIGINAL_ENGINEERING_RESULT
    assert sha256_file(path) == ORIGINAL_ENGINEERING_RESULT_SHA256
    regenerated = regenerate_p2f1_inference(load_archived_engineering_result(ROOT))
    assert regenerated["gpu_forwards_repeated"] is False
    for row in regenerated["doses"]:
        paired = row["paired_treatment_minus_isotropic"]
        assert paired["ci_method"] == "paired_prompt_student_t"
        assert paired["critical_value"] == pytest.approx(2.3646242515927844)
        assert paired["ci95"][0] < 0.0 < paired["ci95"][1]
        assert row["archived_paired_prompt_comparison"]["used_normal_1_96_fallback"]
        assert row["archived_paired_prompt_comparison"]["two_sided_p"] is None


def test_prompt_partitions_are_disjoint() -> None:
    records = [
        {
            "record_id": f"r{index:02d}",
            "research_category": "desperation" if index % 2 == 0 else "relaxation",
            "topic": f"topic-{index % 3}",
        }
        for index in range(12)
    ]
    tokens = [[index, index + 1] for index in range(12)]
    forbidden_ids: set[str] = set()
    forbidden_topics: set[str] = set()
    forbidden_sequences: set[str] = set()
    first = _take_prompts(
        records,
        tokens,
        n_prompts=4,
        forbidden_ids=forbidden_ids,
        forbidden_topics=forbidden_topics,
        forbidden_sequences=forbidden_sequences,
    )
    second = _take_prompts(
        records,
        tokens,
        n_prompts=4,
        forbidden_ids=forbidden_ids,
        forbidden_topics=forbidden_topics,
        forbidden_sequences=forbidden_sequences,
    )
    assert set(first).isdisjoint(second)
    assert len(first) == 4
    assert len(second) == 4


def test_reserved_partitions_and_failed_prompts_are_disjoint() -> None:
    partitions = reserve_prompt_partitions(ROOT)
    construction = set(partitions["construction_record_ids"])
    calibration = set(partitions["calibration_record_ids"])
    evaluation = set(partitions["prospective_evaluation_record_ids"])
    failed_ids = set(FAILED_EVALUATION_RECORD_IDS)
    assert construction.isdisjoint(calibration)
    assert construction.isdisjoint(evaluation)
    assert calibration.isdisjoint(evaluation)
    assert evaluation.isdisjoint(failed_ids)
    assert partitions["n_construction"] == 64
    assert partitions["n_calibration"] == 16
    assert partitions["n_prospective_evaluation"] == 48
    assert partitions["sealed_test_accessed"] is False


def test_routing_jacobian_matches_finite_difference() -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    tokens = [3, 1, 4, 1, 5, 9, 2, 6]
    jacobian = prompt_routing_jacobian(model, tokens, target_expert=0)
    finite = finite_difference_directional_derivative(
        model, tokens, jacobian["direction"], target_expert=0
    )
    relative = abs(
        finite["directional_derivative"] - jacobian["gradient_norm"]
    ) / jacobian["gradient_norm"]
    assert jacobian["accounts_for_reinjection"] is True
    assert relative < 0.05
    constructed = construct_routing_jacobian_direction(
        model, [tokens, [1, 2, 3, 4, 5, 6, 7, 8]], target_expert=0
    )
    norm = math.sqrt(
        math.fsum(float(v) * float(v) for v in constructed["direction"])
    )
    assert constructed["construction_uses_evaluation_prompts"] is False
    assert norm == pytest.approx(1.0)


def test_fp32_site_fidelity_and_paid_flags() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    states = [rng.normal(size=16) * 10.0 for _ in range(3)]
    direction = rng.normal(size=16)
    direction = direction / np.linalg.norm(direction)
    fp32 = realized_fp32_perturbation(states[0], direction * 0.25)
    assert fp32["accepted_dose"] is True
    comparison = compare_site_fidelity(states, direction, [0.25, 2.0])
    assert comparison["doses"][1]["fp32_all_accepted"] is True
    assert PAID_EXECUTION_AUTHORIZED is False
    assert T013_STARTED is False
    assert SEALED_TEST_ACCESSED is False
    assert ENGINEERING_DOSE_GRID == (0.25, 1.125, 2.0)


def test_failed_evaluation_states_authenticate() -> None:
    authenticated = authenticate_failed_evaluation_states(ROOT)
    assert authenticated["ok"] is True
    assert len(authenticated["states"]) == 8


def test_committed_design_artifacts_preserve_locks() -> None:
    design = json.loads((ARTIFACTS / "experimental_design.json").read_text())
    magnitudes = json.loads((ARTIFACTS / "magnitudes.json").read_text())
    inference = json.loads((ARTIFACTS / "p2f1_student_t_regeneration.json").read_text())
    dominance = json.loads((ARTIFACTS / "prompt_dominance.json").read_text())
    assert design["paid_execution_authorized"] is False
    assert design["higher_precision_assumed_to_resolve_p2f1"] is False
    assert design["policy_selection_uses_routing_effects"] is False
    assert design["statistical_design"]["n_evaluation"] == 48
    assert design["statistical_design"]["power_evaluation"]["approx_power"] >= 0.80
    assert magnitudes["dose_0_25_bf16_status"] == "rejected_by_fidelity_thresholds"
    assert magnitudes["bf16_empirical_floor"]["empirical_floor"] >= 0.58
    assert magnitudes["jacobian_direction_magnitudes"]["established"] is False
    assert inference["original_negative_results_preserved"] is True
    assert dominance["direction_is_local_routing_jacobian"] is False
    rebuilt = experimental_design(
        json.loads((ARTIFACTS / "prompt_partitions.json").read_text()),
        json.loads((ARTIFACTS / "natural_sd.json").read_text()),
        magnitudes,
    )
    assert rebuilt["compute_estimates"]["projected_usd_total"] == pytest.approx(
        design["compute_estimates"]["projected_usd_total"]
    )
