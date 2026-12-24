"""T013-T016 exploratory pilot implementation tests. No paid execution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from modal_jobs.ipr03_a_gpu import launch_detached_gpu_pilot

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.analysis import analyze_prompt_packs
from routerinterp.representations.ipr03_a.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_a.build import run_ipr03_a_implementation
from routerinterp.representations.ipr03_a.costs import verify_runtime_and_reservations
from routerinterp.representations.ipr03_a.directions import load_exploratory_directions
from routerinterp.representations.ipr03_a.dose import load_calibration_states
from routerinterp.representations.ipr03_a.estimands import h3_odd_even
from routerinterp.representations.ipr03_a.execution import run_prompt_pack
from routerinterp.representations.ipr03_a.fidelity import (
    check_signed_perturbations_from_cached_a,
)
from routerinterp.representations.ipr03_a.lifecycle import (
    RefusingPilotBackend,
    launch_pilot_campaign,
    recover_without_relaunch,
    supervise_pilot_launch,
)
from routerinterp.representations.ipr03_a.packaging import verify_isolated_replica
from routerinterp.representations.ipr03_a.records import historical_record_corrections
from routerinterp.representations.ipr03_a.replay import SCIENTIFIC_REPLAY_CRITERIA
from routerinterp.representations.ipr03_a.routing import classify_isotropic_sensitivity
from routerinterp.representations.ipr03_a.spec import (
    EXPECTED_DISCOVERY_SD,
    N_SIGNED_PERTURBATIONS,
)
from routerinterp.representations.ipr03_a.stats import (
    aggregate_topic_contrast,
    draw_level_contrasts,
)
from routerinterp.representations.ipr03_a.worker import (
    run_cpu_fixture_worker,
    run_path_c_worker,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def _unit_rows(dim: int, n: int, seed: int = 0) -> list[dict[str, object]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    rows = []
    for index in range(n):
        vector = rng.normal(size=dim)
        vector = vector / np.linalg.norm(vector)
        rows.append(
            {
                "name": "treatment" if index == 0 else f"control_{index:02d}",
                "family": "treatment" if index == 0 else (
                    "isotropic" if index <= 4 else "discriminant"
                ),
                "draw": None if index == 0 else index,
                "is_treatment": index == 0,
                "vector": vector,
            }
        )
    return rows


def test_production_directions_and_cached_calibration_fidelity() -> None:
    directions = load_exploratory_directions()
    assert len(directions) == 25
    state = load_calibration_states()[0]["state"]
    result = check_signed_perturbations_from_cached_a(
        state, directions, dose=EXPECTED_DISCOVERY_SD
    )
    assert result["n_signed_perturbations"] == N_SIGNED_PERTURBATIONS
    assert result["ok"] is True
    assert result["n_accepted"] == 50


def test_isolated_replica_packages_runtime_and_excludes_sealed_test() -> None:
    replica = verify_isolated_replica()
    assert replica["ok"] is True
    assert replica["n_calibration_carried_chunks"] == 16
    assert replica["sealed_test_absent"] is True
    assert replica["executed_dependency_loading"] is True


def test_student_t_is_primary_and_bootstrap_is_sensitivity() -> None:
    values = [0.1, 0.2, 0.0, 0.3, -0.1, 0.05, 0.02, 0.04, 0.01, 0.07, 0.08, 0.09]
    topics = [f"t{i}" for i in range(12)]
    report = aggregate_topic_contrast(values, topics)
    assert report["primary"]["method"] == "topic_level_student_t_95"
    assert report["bootstrap_sensitivity"]["method"] == (
        "topic_bootstrap_sensitivity_only"
    )
    assert report["confirmatory_significance_claimed"] is False
    draws = draw_level_contrasts(0.2, [0.01, 0.02, 0.03, 0.00])
    assert draws["tail_rank_claimed"] is False
    assert draws["family_range"] == pytest.approx(0.03)
    insensitive = classify_isotropic_sensitivity(0.01)
    assert insensitive["instrument_insensitive"] is True
    sensitive = classify_isotropic_sensitivity(0.03)
    assert sensitive["instrument_insensitive"] is False
    odd_even = h3_odd_even(0.4, -0.2)
    assert odd_even["odd"] == pytest.approx(0.3)
    assert odd_even["even"] == pytest.approx(0.1)


def test_cpu_fixture_pathway_identities_and_clamp_window() -> None:
    cfg = tiny_fixture_config(loop_times=4)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 5))
    directions = _unit_rows(int(model.cfg.model_dim), 25)
    result = run_cpu_fixture_worker(
        {
            "model": model,
            "tokens": tokens,
            "directions": directions,
            "dose": 1.0,
            "max_signed_packs": 4,
        }
    )
    assert result["ok"] is True
    assert result["cached_A"]["equivalent_recapture"] is True
    assert result["cached_A"]["clamp_to_self"] is True
    assert result["cached_A"]["replay_to_self"] is True
    assert result["fidelity"]["n_signed_perturbations"] == 50
    assert result["clamp_layers"] == [2, 3, 4]
    assert result["measurement_layers"] == [2, 3, 4]
    assert result["readout_iteration"] == 2
    assert result["contacted_modal"] is False
    pack = result["packs"][0]
    assert pack["mechanical_replay"]["ok"] is True
    assert pack["mechanical_replay"]["n_declared_sites"] == 9
    assert pack["scientific_replay"]["kind"] == "scientific_replay_correspondence"
    assert pack["scientific_replay"]["criteria"] == SCIENTIFIC_REPLAY_CRITERIA
    assert "realized_sha256" in pack["gpu_realized_B"]
    assert "realized_sha256" in pack["gpu_realized_C"]
    assert result["n_forwards"] == 4 + 3 * 4
    assert result["fidelity"]["positive_and_negative_matched_separately"] is True
    assert set(tuple(site) for site in pack["override_sites_C"]) == {
        (iteration, layer) for iteration in (1, 2, 3) for layer in (2, 3, 4)
    }


def test_full_fixture_pack_supports_exploratory_analysis() -> None:
    cfg = tiny_fixture_config(loop_times=4)
    model = build_tiny_huginn(seed=1, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 6))
    directions = _unit_rows(int(model.cfg.model_dim), 25, seed=3)
    packed = run_prompt_pack(
        model,
        tokens,
        directions,
        dose=1.0,
        fixture=True,
    )
    rows = []
    for index in range(12):
        rows.append(
            {
                "record_id": f"fixture-{index}",
                "topic": f"topic-{index}",
                "packs": packed["packs"],
            }
        )
    analysis = analyze_prompt_packs(rows)
    assert analysis["exploratory_only"] is True
    assert analysis["h2_outcome"] == "iteration_2_independent_readout"
    assert analysis["h2_B_minus_C"]["primary"]["n_topics"] == 12
    assert analysis["h1_natural_correspondence"]["n_prompts"] == 12
    assert "isotropic" in analysis["h2_family_B_minus_C"]
    assert "isotropic" in analysis["h3_family_odd"]
    first_draws = next(iter(analysis["draw_level"].values()))
    assert "B_minus_C" in first_draws["isotropic"]
    assert analysis["confirmatory_significance_claimed"] is False
    assert packed["readout_iteration"] == 2
    assert packed["packs"][0]["readout_method"] == "cpu_fixture_state_mean"


def test_supervision_refuses_paid_launch_and_recovers_without_relaunch(
    tmp_path: Path,
) -> None:
    with pytest.raises(PreflightError, match="paid execution"):
        supervise_pilot_launch(
            payload={"invocation_id": "pilot-0", "git_commit_sha": "abc"},
            backend=RefusingPilotBackend(),
            output_dir=tmp_path,
        )
    recovered = recover_without_relaunch(tmp_path)
    assert recovered["relaunch"] is False
    with pytest.raises(PreflightError, match="paid execution"):
        refuse_paid_execution()


def test_record_corrections_preserve_failures_and_hashes() -> None:
    records = historical_record_corrections()
    assert records["historical_failures"]["prospective"]["preserved"] is True
    assert records["historical_failures"]["relative_dose"]["preserved"] is True
    relative = records["historical_failures"]["relative_dose"]
    assert relative["evaluation_started"] is False
    assert records["historical_failures"]["integration_p2f2"]["n_rejected_prompts"] == 8
    assert records["historical_failures"]["integration_p2f1"][
        "p2f1_interpretable_as_accepted_dose"
    ] is False
    assert records["conditional_recovery_history"][
        "deployment_only_recovery_launch_rejected"
    ]
    assert records["conditional_recovery_history"]["measured_usd"] == pytest.approx(
        0.046992
    )
    cosine = records["activation_space_probe_cosine"]["activation_space_cosine_iter0"]
    assert cosine == pytest.approx(0.5541069931488340)
    run_ipr03_a_implementation()
    matrix = json.loads(
        (
            repo_root()
            / "execution_records"
            / "ipr_03_a"
            / "c1_c6_acceptance_matrix.json"
        ).read_text(encoding="utf-8")
    )
    assert [row["id"] for row in matrix["rows"]] == [
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
    ]
    findings = json.loads(
        (
            repo_root()
            / "execution_records"
            / "ipr_03_a"
            / "production_findings_matrix.json"
        ).read_text(encoding="utf-8")
    )
    assert [row["id"] for row in findings["rows"]] == [
        "F1",
        "F2",
        "F3",
        "F4",
        "F5",
        "F6",
        "F7",
        "F8",
    ]


class _MockBackend:
    contacted_modal = False

    def spawn(self, payload):
        del payload
        return {"app_id": "ap-pilot", "function_call_id": "fc-pilot"}

    def poll_call(self, function_call_id: str, *, timeout_seconds=None):
        del function_call_id, timeout_seconds
        return {"ok": True, "stage": "exploratory_causal_pilot"}

    def volume_get(self, remote: str, dest: Path) -> dict:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "t013_started": False,
                    "sealed_test_accessed": False,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (dest / "raw_measurements.json").write_text("{}\n", encoding="utf-8")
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


def test_production_worker_and_launcher_refuse_paid_and_fixture_privileges(
    tmp_path: Path,
) -> None:
    with pytest.raises(PreflightError, match="paid execution"):
        launch_detached_gpu_pilot({"invocation_id": "pilot-0"})
    with pytest.raises(PreflightError, match="paid execution"):
        run_path_c_worker({"output_dir": str(tmp_path), "root": str(repo_root())})
    with pytest.raises(PreflightError, match="fixture privileges"):
        run_path_c_worker(
            {
                "output_dir": str(tmp_path),
                "allow_test_fixture_loader": True,
            },
            require_paid_authorization=False,
            fixture_model=object(),
        )


def test_mock_lifecycle_persists_identity_and_settles(tmp_path: Path) -> None:
    result = launch_pilot_campaign(
        payload={"invocation_id": "IPR-03-A-exploratory-pilot-0"},
        backend=_MockBackend(),
        output_dir=tmp_path,
        require_paid_authorization=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
        settlement_wait_seconds=0.0,
    )
    assert result["ok"] is True
    assert result["identity_persisted_before_monitoring"] is True
    assert result["automatic_relaunch"] is False
    assert (tmp_path / "launch_identity.json").is_file()
    recovered = recover_without_relaunch(tmp_path)
    assert recovered["relaunch"] is False
    runtime = verify_runtime_and_reservations()
    assert runtime["timeout_1800s_supported"] is True
    assert runtime["forwards_per_prompt"] == 154
    assert runtime["sequential_peak_usd"] <= 4.0
