"""IPR-03 prospective P2-F1/P2-F2 evaluation preparation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from modal_jobs.ipr03_prospective_gpu import packaged_discovery_inputs

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prospective.aggregate import (
    aggregate_evaluation_chunks,
)
from routerinterp.representations.ipr03_prospective.archive import (
    archive_calibration_checkpoints,
)
from routerinterp.representations.ipr03_prospective.authorization import (
    prospective_paid_permitted,
    refuse_sealed_test,
    refuse_t013,
    require_evaluation_locked,
    require_prospective_authorized,
)
from routerinterp.representations.ipr03_prospective.build import (
    run_prospective_prep,
)
from routerinterp.representations.ipr03_prospective.costs import (
    prospective_cost_estimate,
)
from routerinterp.representations.ipr03_prospective.dominance import (
    evaluate_dominance_gate,
)
from routerinterp.representations.ipr03_prospective.freeze import (
    freeze_calibrated_direction,
    require_frozen_doses,
)
from routerinterp.representations.ipr03_prospective.lifecycle import (
    launch_prospective_campaign,
)
from routerinterp.representations.ipr03_prospective.outcomes import (
    classify_prospective_outcome,
)
from routerinterp.representations.ipr03_prospective.partitions import (
    load_frozen_partitions,
)
from routerinterp.representations.ipr03_prospective.power import (
    assess_evaluation_power,
)
from routerinterp.representations.ipr03_prospective.spec import (
    FROZEN_DIRECTION_SHA256,
    FROZEN_DOSES,
    N_ISOTROPIC_CONTROLS,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    PROSPECTIVE_EVALUATION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_prospective.supervise import (
    supervise_prospective_campaign,
)
from routerinterp.representations.ipr03_prospective.worker import (
    run_preflight_worker,
    run_prospective_worker,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    InstrumentedTorchFixture,
)

ROOT = repo_root()


class _MockBackend:
    contacted_modal = False

    def spawn(self, payload):
        del payload
        return {"app_id": "ap-prospective", "function_call_id": "fc-prospective"}

    def poll_call(self, function_call_id: str, *, timeout_seconds=None):
        del function_call_id, timeout_seconds
        return {"ok": True, "stage": "prospective_positive_control"}

    def volume_get(self, remote: str, dest: Path) -> dict:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "prospective_evaluation_executed": True,
                    "t013_started": False,
                    "sealed_test_accessed": False,
                    "p2f2": {"realizations": [{"accepted_dose": True}]},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (dest / "evidence_hashes.json").write_text("{}\n", encoding="utf-8")
        (dest / "monitor.json").write_text('{"status": "complete"}\n', encoding="utf-8")
        ckpt = dest / "checkpoints"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "checkpoint_manifest.json").write_text(
            '{"chunks": []}\n', encoding="utf-8"
        )
        return {"returncode": 0, "remote": remote, "dest": str(dest)}

    def volume_commit(self):
        return {"ok": True, "committed": True}

    def stop_app(self, app_id: str):
        return {
            "ok": True,
            "verified": True,
            "verified_termination": True,
            "app_id": app_id,
        }

    def capture_billing(self, app_id: str):
        return {"measured_usd": 0.12, "app_id": app_id}


def test_paid_execution_evaluation_t013_and_sealed_remain_locked() -> None:
    assert PAID_EXECUTION_AUTHORIZED is False
    assert PROSPECTIVE_EVALUATION_AUTHORIZED is False
    assert T013_STARTED is False
    assert SEALED_TEST_ACCESSED is False
    assert prospective_paid_permitted() is False
    require_evaluation_locked()
    with pytest.raises(PreflightError, match="paid execution is not authorized"):
        require_prospective_authorized()
    with pytest.raises(PreflightError, match="T013 remains unauthorized"):
        refuse_t013()
    with pytest.raises(PreflightError, match="sealed-test access remains unauthorized"):
        refuse_sealed_test()
    with pytest.raises(PreflightError, match="paid execution is not authorized"):
        supervise_prospective_campaign(root=ROOT)


def test_frozen_direction_doses_and_policy() -> None:
    frozen = freeze_calibrated_direction(ROOT)
    assert frozen["sha256"] == FROZEN_DIRECTION_SHA256
    assert frozen["policy"] == "bf16_incumbent"
    assert frozen["attention_backend"] == "sdpa_flash"
    assert frozen["doses"] == [0.60, 1.125, 2.0]
    assert require_frozen_doses(FROZEN_DOSES) == [0.60, 1.125, 2.0]
    with pytest.raises(PreflightError, match="frozen doses"):
        require_frozen_doses((0.25, 1.125, 2.0))


def test_partitions_preserve_separation_and_block_64_topic_expansion() -> None:
    partitions = load_frozen_partitions(ROOT)
    evaluation = set(partitions["evaluation_record_ids"])
    assert partitions["n_prospective_evaluation"] == 48
    assert partitions["n_evaluation_topics"] == 48
    assert partitions["n_discovery_unique_topics"] == 60
    assert partitions["n_unused_unique_topics_after_separation"] == 0
    assert partitions["expansion_to_64_independent_topics_feasible"] is False
    assert evaluation.isdisjoint(partitions["construction_record_ids"])
    assert evaluation.isdisjoint(partitions["calibration_record_ids"])
    assert partitions["prompt_level_independence"] is True
    assert partitions["topic_level_independence_from_construction"] is False
    assert partitions["all_evaluation_topics_represented_during_construction"] is True
    assert partitions["n_evaluation_topics_represented_during_construction"] == 48


def test_power_assessment_for_48_and_64_topics() -> None:
    power = assess_evaluation_power(
        n_evaluation_topics=48,
        expansion_feasible=False,
        root=ROOT,
    )
    assert power["headline"] == "dose_specific_scenario_analyses"
    assert power["superseded_headline_joint_power"] is True
    assert power["retain_48_evaluation_prompts"] is True
    assert power["prompt_level_independence"] is True
    assert power["topic_level_independence_from_construction"] is False
    assert power["expansion_feasible_without_breaking_separation"] is False
    historical = power["historical_old_direction"]
    assert historical["direction_is_local_routing_jacobian"] is False
    assert power["jacobian_direction_assumptions"]["status"] == (
        "assumptions_not_measurements"
    )
    assert {row["dose"] for row in power["dose_scenarios"]} == {0.60, 1.125, 2.0}
    assert any(row["n_flips"] == 6 for row in power["low_dose_scenarios"])
    assert "P2-F1 paired superiority" in power["success_gates"]
    assert "leave-one-prompt-out dominance" in power["success_gates"]
    assert power["inference_conditional_on_fixed_isotropic_ensemble"] is True
    assert "6" in power["cross_dose_dependence"][
        "independent_joint_all_success_gates"
    ]


def test_itemized_ceiling_covers_timeout_reservation() -> None:
    cost = prospective_cost_estimate()
    assert cost["n_prompts"] == 48
    assert cost["n_doses"] == 3
    assert cost["n_directions_per_dose"] == 1 + N_ISOTROPIC_CONTROLS
    assert cost["n_forward_equivalents"] == 48 * 3 * 33 * 4
    assert cost["reservation_model"] == "sequential_one_invocation_at_a_time"
    assert cost["proposed_ceiling_usd"] == 16.00
    assert cost["ceiling_covers_sequential_peak"] is True
    assert cost["sequential_peak_usd"] < 16.00
    assert cost["projected_usd_total"] < 16.00
    assert cost["timeout_reservation_usd_total"] > 16.00
    assert cost["paid_execution_authorized"] is False
    assert all(item["within_50_percent_timeout"] for item in cost["invocations"])
    assert cost["n_prompts_per_invocation"] == 4
    assert cost["n_evaluation_invocations"] == 12
    assert cost["n_invocations"] == 13
    assert cost["preflight_included_in_ceiling"] is True
    assert cost["preflight"]["n_numerical_perturbations"] == 4752
    assert cost["preflight"]["within_one_invocation_reservation"] is True
    assert cost["preflight"]["within_50_percent_timeout"] is True


def test_checkpoint_archive_preserves_calibration_contents() -> None:
    archive = archive_calibration_checkpoints(ROOT)
    assert archive["ok"] is True
    assert archive["recomputation_required"] is False
    assert archive["n_carried_chunks"] == 16
    assert "chunk_magnitude_calibration.json" in archive["sha256"]
    hashes = json.loads(
        (
            ROOT
            / "execution_records/ipr_03_calibration/production/"
            / "retrieved_file_hashes.json"
        ).read_text(encoding="utf-8")
    )["sha256"]
    archived = ROOT / archive["archive"] / "chunk_jacobian_bf16_incumbent_0000.json"
    expected = hashes[
        "outputs/checkpoints/chunk_jacobian_bf16_incumbent_0000.json"
    ]
    assert archive["sha256"]["chunk_jacobian_bf16_incumbent_0000.json"] == expected
    assert archived.is_file()
    source = (
        ROOT
        / "execution_records/ipr_03_calibration/production/retrieved/outputs/"
        "checkpoints/chunk_jacobian_bf16_incumbent_0000.json"
    )
    if source.is_file():
        assert archived.read_bytes() == source.read_bytes()


def test_discovery_and_frozen_direction_are_packaged() -> None:
    packaged = packaged_discovery_inputs()
    remotes = {item[1] for item in packaged}
    assert any(path.endswith("direction.json") for path in remotes)
    assert any(path.endswith("prompt_partitions.json") for path in remotes)


def test_fixture_worker_runs_frozen_dose_p2_grid(tmp_path: Path) -> None:
    model = InstrumentedTorchFixture(dim=32, seed=0)
    tokens = [list(range(8, 16)) for _ in range(8)]
    result = run_prospective_worker(
        {
            "stage": "prospective_positive_control",
            "output_dir": str(tmp_path / "worker"),
            "token_batches": tokens,
        },
        fixture_model=model,
        require_paid_authorization=False,
    )
    assert result["ok"] is True
    assert result["doses"] == [0.60, 1.125, 2.0]
    assert result["n_isotropic_controls"] == 32
    assert result["p2f1"]["n_prompts"] == 8
    assert result["t013_started"] is False
    assert result["sealed_test_accessed"] is False
    assert (tmp_path / "worker" / "raw_measurements.json").is_file()
    with pytest.raises(PreflightError, match="caller-supplied direction or doses"):
        run_prospective_worker(
            {
                "stage": "prospective_positive_control",
                "output_dir": str(tmp_path / "bad"),
                "token_batches": tokens,
                "doses": [0.25, 1.125, 2.0],
            },
            fixture_model=model,
            require_paid_authorization=False,
        )


def test_chunked_fixture_results_merge_before_inference(tmp_path: Path) -> None:
    model = InstrumentedTorchFixture(dim=32, seed=0)
    tokens = [list(range(8, 16)) for _ in range(8)]
    chunks = []
    for start in (0, 4):
        result = run_prospective_worker(
            {
                "stage": "prospective_positive_control",
                "output_dir": str(tmp_path / f"chunk_{start}"),
                "token_batches": tokens[start : start + 4],
                "prompt_start": start,
            },
            fixture_model=model,
            require_paid_authorization=False,
        )
        chunks.append(result)
    merged = aggregate_evaluation_chunks(
        chunks,
        expected_prompts=8,
        require_frozen_direction=False,
        require_success_gates=False,
    )
    assert merged["n_prompts"] == 8
    assert merged["chunks_merged_before_inference"] is True
    assert merged["p2f1"]["n_prompts"] == 8
    assert merged["p2f2"]["ok"] is True
    assert [row["dose"] for row in merged["p2f1"]["doses"]] == [0.60, 1.125, 2.0]


def test_raw_measurements_are_written_before_failed_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = InstrumentedTorchFixture(dim=32, seed=0)
    tokens = [list(range(8, 16)) for _ in range(8)]

    def _fail_validation(result, *, n_prompts, fixture):
        del result, n_prompts, fixture
        return {
            "ok": False,
            "failures": ["forced scientific gate failure"],
            "validated_after_raw_write": True,
        }

    monkeypatch.setattr(
        "routerinterp.representations.ipr03_prospective.worker.validate_evaluation_result",
        _fail_validation,
    )
    with pytest.raises(PreflightError, match="raw measurements were written"):
        run_prospective_worker(
            {
                "stage": "prospective_positive_control",
                "output_dir": str(tmp_path / "failed"),
                "token_batches": tokens,
            },
            fixture_model=model,
            require_paid_authorization=False,
        )
    raw = json.loads((tmp_path / "failed" / "raw_measurements.json").read_text())
    written = json.loads((tmp_path / "failed" / "result.json").read_text())
    assert raw["p2f1"]["n_prompts"] == 8
    assert written["ok"] is False
    assert written["raw_measurements_preserved"] is True
    assert (tmp_path / "failed" / "worker_failure.json").is_file()


def test_negative_aggregate_is_returned_without_raising(tmp_path: Path) -> None:
    model = InstrumentedTorchFixture(dim=32, seed=0)
    tokens = [list(range(8, 16)) for _ in range(8)]
    chunks = []
    for start in (0, 4):
        chunks.append(
            run_prospective_worker(
                {
                    "stage": "prospective_positive_control",
                    "output_dir": str(tmp_path / f"neg_{start}"),
                    "token_batches": tokens[start : start + 4],
                    "prompt_start": start,
                },
                fixture_model=model,
                require_paid_authorization=False,
            )
        )
    chunks[0]["p2f1"]["doses"][0]["prompt_archive"][0]["realized"][
        "accepted_dose"
    ] = False
    chunks[0]["ok"] = False
    merged = aggregate_evaluation_chunks(
        chunks,
        expected_prompts=8,
        require_frozen_direction=False,
        require_success_gates=True,
    )
    assert merged["ok"] is False
    assert merged["p2f2"]["ok"] is False
    assert merged["negative_aggregate_preserved"] is True
    assert merged["p2f1"]["doses"][0]["prompt_archive"]
    assert merged["outcome"] == "FAIL"
    assert merged["failure_class"] == "numerical_failure"
    assert merged["p2f1"]["doses"][0]["control_matching_complete"] in {True, False}


def test_dominance_gate_sparse_single_prompt_null_and_adverse() -> None:
    sparse_effects = [0.08] * 6 + [0.0] * 42
    sparse = evaluate_dominance_gate(
        treatment_effects=sparse_effects,
        paired_differences=sparse_effects,
    )
    assert sparse["n_supporting_prompts"] == 6
    assert sparse["supporting_prompt_requirement_met"] is True
    dominated_effects = [0.40] + [0.0] * 47
    dominated = evaluate_dominance_gate(
        treatment_effects=dominated_effects,
        paired_differences=dominated_effects,
    )
    assert dominated["leave_one_prompt_out_lower_bound_positive"] is False
    assert dominated["ok"] is False
    null = evaluate_dominance_gate(
        treatment_effects=[0.0] * 48,
        paired_differences=[0.0] * 48,
    )
    assert null["ok"] is False
    adverse = evaluate_dominance_gate(
        treatment_effects=[-0.03] * 48,
        paired_differences=[-0.03] * 48,
    )
    assert adverse["ok"] is False
    genuine = evaluate_dominance_gate(
        treatment_effects=[0.04] * 48,
        paired_differences=[0.03] * 48,
    )
    assert genuine["ok"] is True
    assert sparse["ok"] is True


def test_outcome_classification_pass_inconclusive_and_fail() -> None:
    passed = classify_prospective_outcome(
        numerical_ok=True,
        integrity_ok=True,
        directional_ok=True,
        superiority_ok=True,
        dominance_ok=True,
        mean_paired_positive=True,
    )
    assert passed["outcome"] == "PASS"
    inconclusive = classify_prospective_outcome(
        numerical_ok=True,
        integrity_ok=True,
        directional_ok=True,
        superiority_ok=False,
        dominance_ok=True,
        mean_paired_positive=True,
    )
    assert inconclusive["outcome"] == "INCONCLUSIVE"
    numerical = classify_prospective_outcome(
        numerical_ok=False,
        integrity_ok=True,
        directional_ok=True,
        superiority_ok=True,
        dominance_ok=True,
        mean_paired_positive=True,
    )
    assert numerical["outcome"] == "FAIL"
    assert numerical["failure_class"] == "numerical_failure"
    scientific = classify_prospective_outcome(
        numerical_ok=True,
        integrity_ok=True,
        directional_ok=False,
        superiority_ok=False,
        dominance_ok=False,
        mean_paired_positive=False,
    )
    assert scientific["outcome"] == "FAIL"
    assert scientific["failure_class"] == "scientific_failure"


def test_fixture_numerical_preflight_archives_matched_perturbations(
    tmp_path: Path,
) -> None:
    model = InstrumentedTorchFixture(dim=32, seed=0)
    tokens = [list(range(8, 16)) for _ in range(4)]
    result = run_preflight_worker(
        {
            "stage": "numerical_preflight",
            "output_dir": str(tmp_path / "preflight"),
            "token_batches": tokens,
        },
        fixture_model=model,
        require_paid_authorization=False,
    )
    assert result["ok"] is True
    assert result["n_prompts"] == 4
    assert result["n_perturbations"] == 4 * 3 * 33
    assert result["intervention_packs_executed"] is False
    archive = json.loads(
        (tmp_path / "preflight" / "preflight_archive.json").read_text()
    )
    assert archive["nominal_dose_approximation"] is False
    assert archive["matching_algorithm"] == "realized_norm_binary_search"
    assert any(row["kind"] == "treatment" for row in archive["rows"])
    assert any(row["kind"] == "isotropic_control" for row in archive["rows"])
    states = json.loads((tmp_path / "preflight" / "carried_states.json").read_text())
    assert states["n_prompts"] == 4
    assert all(row["state_sha256"] for row in states["states"])


def test_pretrained_aggregation_requires_routing_reproduction(
    tmp_path: Path,
) -> None:
    model = InstrumentedTorchFixture(dim=32, seed=0)
    tokens = [list(range(8, 16)) for _ in range(8)]
    chunks = []
    for start in (0, 4):
        chunks.append(
            run_prospective_worker(
                {
                    "stage": "prospective_positive_control",
                    "output_dir": str(tmp_path / f"route_{start}"),
                    "token_batches": tokens[start : start + 4],
                    "prompt_start": start,
                },
                fixture_model=model,
                require_paid_authorization=False,
            )
        )
    merged = aggregate_evaluation_chunks(
        chunks,
        expected_prompts=8,
        require_frozen_direction=False,
        require_success_gates=False,
        require_routing_reproduction=True,
    )
    assert merged["ok"] is False
    assert any(
        "routing-reproduction" in item for item in merged["gate_failures"]
    )
    assert merged["p2f1"]["doses"][0]["summary"]["mean_B_minus_C"] is not None
    assert merged["integrity_checks"]["C_and_D_are_integrity_checks"] is True
    assert merged["inference_conditional_on_fixed_isotropic_ensemble"] is True


def test_lifecycle_and_prep_artifacts(tmp_path: Path) -> None:
    launched = launch_prospective_campaign(
        payload={"stage": "prospective_positive_control"},
        backend=_MockBackend(),
        output_dir=tmp_path / "lifecycle",
        require_paid_authorization=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
    )
    assert launched["ok"] is True
    payload = run_prospective_prep(ROOT)
    assert payload["ok"] is True
    assert payload["frozen_direction"]["sha256"] == FROZEN_DIRECTION_SHA256
    dest = ROOT / OUTPUT_DIR
    for name in (
        "REPORT.md",
        "METHODOLOGY_AMENDMENT.md",
        "methodology_amendment.json",
        "acceptance_criteria.json",
        "expenditure.json",
        "joint_power.json",
        "artifact_hashes.json",
        "acceptance_matrix.json",
        "amendment_hashes.json",
        "IPR-03-PROSPECTIVE-CONDITIONS.md",
        "IPR-03-PROSPECTIVE-ACCEPTANCE.md",
    ):
        assert (dest / name).is_file()
    amendment = json.loads((dest / "methodology_amendment.json").read_text())
    assert amendment["status"] == "implemented_pending_independent_scientific_review"
    assert amendment["paid_execution_authorized"] is False
    assert amendment["proposed_ceiling_usd"] == 16.00
    assert amendment["half_nonzero_requirement_removed"] is True
    assert amendment["topic_level_independence_from_construction"] is False
    assert amendment["baseline_forward_caching"] is False
    matrix = json.loads((dest / "acceptance_matrix.json").read_text())
    assert set(matrix["conditions"]) == {"C1", "C2", "C3", "C4", "C5", "C6"}
    assert all(
        row["scientific_gate"] == "unexecuted" for row in matrix["conditions"].values()
    )
    report = (dest / "REPORT.md").read_text(encoding="utf-8")
    assert "Prompt-level independence is preserved" in report
    assert "APPROVED WITH CONDITIONS" in report
    assert "Proposed cumulative campaign ceiling: $16.00" in report
    assert "directional-derivative consistency" in report
    assert "below" in report
    assert "0.80 target" in report
    hashes = json.loads((dest / "amendment_hashes.json").read_text())
    assert hashes["methodology_amendment.json"]
