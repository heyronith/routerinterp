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
from routerinterp.representations.ipr03_prospective.freeze import (
    freeze_calibrated_direction,
    require_frozen_doses,
)
from routerinterp.representations.ipr03_prospective.lifecycle import (
    launch_prospective_campaign,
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
    )
    assert power["current"]["joint_three_dose_independent"] < 0.80
    assert power["candidate_64"]["joint_three_dose_independent"] >= 0.80
    assert power["retain_48_evaluation_prompts"] is True
    assert power["below_target_joint_power"] is True
    assert power["prompt_level_independence"] is True
    assert power["topic_level_independence_from_construction"] is False
    assert power["planning_assumptions"]["planning_mean"] == 0.020
    assert power["planning_assumptions"]["target_power"] == 0.80
    assert power["expansion_feasible_without_breaking_separation"] is False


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
    assert cost["n_invocations"] == 12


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
    ):
        assert (dest / name).is_file()
    amendment = json.loads((dest / "methodology_amendment.json").read_text())
    assert amendment["status"] == "proposed_pending_independent_reviewer_approval"
    assert amendment["paid_execution_authorized"] is False
    assert amendment["proposed_ceiling_usd"] == 16.00
    assert amendment["below_target_joint_power"] is True
    assert amendment["topic_level_independence_from_construction"] is False
    report = (dest / "REPORT.md").read_text(encoding="utf-8")
    assert "Prompt-level independence is preserved" in report
    assert "below the 0.80 target" in report
    assert "Proposed cumulative campaign ceiling: $16.00" in report
