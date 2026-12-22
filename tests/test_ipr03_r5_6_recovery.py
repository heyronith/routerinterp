"""IPR-03-R5.6 parallel production recovery pre-launch checks."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5 import parallel_authorization as auth
from routerinterp.representations.ipr03_r5 import parallel_campaign as campaign
from routerinterp.representations.ipr03_r5 import parallel_orchestration as orch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.test_ipr03_r5_5_parallel_campaign import (  # noqa: E402
    BINDING,
    R54,
    SHA,
    FakeModal,
    _prepared,
    _run,
    valid_probe,
)

R55_EVIDENCE = ROOT / "execution_records/ipr_03_r5_5"


def test_new_invocation_identity_preserves_failed_r55_invocation():
    assert campaign.INVOCATION_ID == "IPR-03-R5_6-production-1"
    assert campaign.CAMPAIGN_ID == "IPR-03-R5_6-production"
    assert campaign.INVOCATION_ID != campaign.FAILED_R55_INVOCATION_ID
    assert campaign.REMOTE_OUTPUT.startswith("ipr03_r5_6/")
    failed = (
        R55_EVIDENCE
        / "lifecycle"
        / campaign.FAILED_R55_CAMPAIGN_ID
        / campaign.FAILED_R55_INVOCATION_ID
    )
    termination = json.loads((failed / "termination.json").read_text())
    assert termination["app_id"] == campaign.FAILED_R55_APP_ID
    assert termination["verified"] is True
    launch = json.loads((failed / "launch_identity.json").read_text())
    assert launch["invocation_id"] == "IPR-03-R5_5-production-1"
    assert (R55_EVIDENCE / "REPORT.md").is_file()


def test_recovery_ceiling_preserves_original_cumulative_ceiling():
    assert campaign.ORIGINAL_CAMPAIGN_CEILING_USD == 15.0
    assert campaign.FAILED_R55_COST_USD == 0.00042182
    assert campaign.RECOVERY_CEILING_USD == pytest.approx(15.0 - 0.00042182, abs=1e-12)
    assert campaign.CAMPAIGN_CEILING_USD == campaign.RECOVERY_CEILING_USD
    reconciliation = json.loads(
        (R55_EVIDENCE / "ledger/reconciliation.json").read_text()
    )
    assert float(reconciliation["settled_usd"]) == campaign.FAILED_R55_COST_USD


def test_owner_authorization_is_recorded_for_r56():
    assert auth.OWNER_LAUNCH_AUTHORIZATION_RECORDED is True
    assert auth.PARALLEL_CAMPAIGN_AUTHORIZED is False
    assert auth.PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED is False
    record = auth.authorization_record()
    assert record["proposed_remaining_expenditure_ceiling_usd"] == 14.99957818
    assert record["owner_launch_authorization_recorded"] is True


def test_owner_authorization_is_required_and_not_recorded(monkeypatch):
    monkeypatch.setattr(auth, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", False)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_AUTHORIZED", False)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED", False)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_AUTHORIZED", True)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(auth.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CAMPAIGN_INVOCATION_ENV, campaign.INVOCATION_ID)
    with pytest.raises(PreflightError, match="refused"):
        auth.require_parallel_campaign_authorized(
            {
                "campaign_id": campaign.CAMPAIGN_ID,
                "invocation_id": campaign.INVOCATION_ID,
            }
        )
    import modal_jobs.ipr03_r5_6_campaign as job

    with pytest.raises(PreflightError):
        job.launch()


def test_failed_r55_invocation_is_not_authorized_for_recovery(monkeypatch):
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_AUTHORIZED", True)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", True)
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(auth.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CAMPAIGN_INVOCATION_ENV, campaign.INVOCATION_ID)
    with pytest.raises(PreflightError):
        auth.require_parallel_campaign_authorized(
            {
                "campaign_id": campaign.FAILED_R55_CAMPAIGN_ID,
                "invocation_id": campaign.FAILED_R55_INVOCATION_ID,
            }
        )


def test_packaged_module_imports_in_isolated_process_with_remote_layout(tmp_path):
    from modal_jobs.ipr03_r5_6_image import remote_layout

    remote_root = remote_layout(tmp_path / "isolated")
    assert (remote_root / "ipr03_r5_6_campaign.py").is_file()
    assert (remote_root / "src/routerinterp").is_dir()
    assert (remote_root / "modal_jobs/ipr03_r5_6_campaign.py").is_file()
    assert not (tmp_path / "isolated/src").exists()
    assert (
        remote_root / "execution_records/ipr_03_r4_1/methodology_lock.json"
    ).is_file()
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    code = r"""
import json, os, shutil, sys
import modal
modal.is_local = lambda: False
assert shutil.which("git") is None
assert os.getcwd() == "/tmp" or True
import importlib
module = importlib.import_module("ipr03_r5_6_campaign")
expected = os.path.join(os.environ["REMOTE_ROOT"], "ipr03_r5_6_campaign.py")
assert os.path.abspath(module.__file__) == os.path.abspath(expected)
from routerinterp.representations.ipr03_r5 import (
    parallel_aggregation,
    parallel_orchestration,
    parallel_units,
    residualized_logistic_probe,
)
from routerinterp.representations.ipr03_r4.lifecycle import _authorize
from routerinterp.representations.ipr03_r4.locks import enforce_methodology_lock
inputs = parallel_units.load_inputs()
lock = enforce_methodology_lock(parallel_units.lock_path())
import numpy, torch
print(json.dumps({
    "module": module.__file__,
    "app": module.APP_NAME,
    "worker": module.campaign_worker is not None,
    "orchestrator": module.campaign_orchestrator is not None,
    "binding": inputs["binding"]["binding_sha256"],
    "iterations": sorted(inputs["features_by_iter"]),
    "lock": lock["lock_sha256"],
    "numpy": numpy.__version__,
    "torch": torch.__version__,
    "image_module_imported": "modal_jobs.ipr03_r5_6_image" in sys.modules,
}))
""".replace('assert os.getcwd() == "/tmp" or True\n', "")
    env = {
        "PATH": str(empty_bin),
        "HOME": str(tmp_path),
        "PYTHONPATH": f"{remote_root / 'src'}:{remote_root}",
        "ROUTERINTERP_ROOT": str(remote_root),
        "REMOTE_ROOT": str(remote_root),
        "MODAL_IS_REMOTE": "1",
    }
    for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if key in os.environ:
            env[key] = os.environ[key]
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=remote_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["worker"] and result["orchestrator"]
    assert result["binding"] == campaign.R54_BINDING_SHA256
    assert result["iterations"] == [0, 1, 2, 3, 4, 5, 7]
    assert result["lock"]
    assert result["image_module_imported"] is False
    assert result["app"] == "routerinterp-ipr03-r5-6-parallel-production-recovery"


def test_orchestrator_to_worker_path_checks_authorization(monkeypatch, tmp_path):
    import modal_jobs.ipr03_r5_6_campaign as job

    from routerinterp.representations.ipr03_r4.lifecycle import _authorize

    payload = {
        "campaign_id": campaign.CAMPAIGN_ID,
        "invocation_id": campaign.INVOCATION_ID,
        "execution_git_sha": SHA,
        "unit_id": campaign.work_items()[1],
        "worker_id": "worker-test",
        "kind": "unit",
    }
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_AUTHORIZED", False)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED", False)
    monkeypatch.setattr(auth, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", False)
    with pytest.raises(PreflightError):
        job.campaign_worker.local(payload)
    with pytest.raises(PreflightError):
        job.campaign_orchestrator.local({**payload, "generation": 0})
    with pytest.raises(PreflightError):
        _authorize("parallel_campaign")

    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_AUTHORIZED", True)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", True)
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(auth.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CAMPAIGN_INVOCATION_ENV, campaign.INVOCATION_ID)
    _authorize("parallel_campaign")
    from routerinterp.representations.ipr03_r5 import parallel_units

    monkeypatch.setattr(job, "OUTPUT_DIR", tmp_path)
    with pytest.raises(PreflightError, match="no persisted assignment"):
        parallel_units.execute_assignment(
            job._identity(payload), output_dir=tmp_path, volume_root=tmp_path
        )
    code = (
        "import json\n"
        "from routerinterp.representations.ipr03_r5.parallel_units import load_inputs\n"
        "inputs = load_inputs()\n"
        "print(json.dumps({'binding': inputs['binding']['binding_sha256'],"
        " 'lock': inputs['methodology_lock_sha256'],"
        " 'integrity': bool(inputs['integrity'])}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
            "ROUTERINTERP_ROOT": str(ROOT),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    inputs = json.loads(proc.stdout.strip().splitlines()[-1])
    assert inputs["binding"] == campaign.R54_BINDING_SHA256
    assert (
        inputs["lock"]
        == (ROOT / "execution_records/ipr_03_r4_1/methodology_lock_expected_sha256.txt")
        .read_text()
        .strip()
    )
    assert inputs["integrity"] is True


def test_recovery_detects_orchestrator_failure_before_campaign_state():
    import modal_jobs.ipr03_r5_6_campaign as job

    result = job.orchestrator_failures(
        initial_call={
            "function_call_id": "fc-initial",
            "status": "failed",
            "error": "RemoteError",
        },
        state=None,
        orchestrator_calls=[],
    )
    assert result["orchestrator_failed"] is True
    assert result["failed_before_campaign_state"] is True


def test_recovery_detects_successor_orchestrator_failure():
    import modal_jobs.ipr03_r5_6_campaign as job

    result = job.orchestrator_failures(
        initial_call={
            "function_call_id": "fc-initial",
            "status": "done",
            "result": {"handed_off": True},
        },
        state={"status": "running"},
        orchestrator_calls=[
            {
                "generation": 1,
                "function_call_id": "fc-successor",
                "status": "failed",
                "error": "startup failure",
            }
        ],
    )
    assert result["orchestrator_failed"] is True
    assert result["failures"][0]["successor"] is True
    running = job.orchestrator_failures(
        initial_call={"status": "done", "result": {"handed_off": True}},
        state={"status": "running"},
        orchestrator_calls=[
            {"generation": 1, "function_call_id": "fc-successor", "status": "pending"}
        ],
    )
    assert running["orchestrator_failed"] is False


def test_finalize_stops_application_when_state_was_never_created(monkeypatch, tmp_path):
    import modal_jobs.ipr03_r5_6_campaign as job

    from routerinterp.representations.t011_r2 import t010_reuse

    monkeypatch.setattr(job, "LIFECYCLE_DIR", tmp_path)
    monkeypatch.setattr(
        job,
        "status",
        lambda: {
            "launch_identity": {"app_id": "ap-test"},
            "initial_orchestrator_call": {"status": "failed"},
            "orchestrator_failure": {
                "orchestrator_failed": True,
                "failed_before_campaign_state": True,
                "failures": [{"generation": 0}],
            },
            "state": None,
        },
    )
    monkeypatch.setattr(
        job, "retrieve_outputs", lambda: {"returncode": 1, "destination": str(tmp_path)}
    )
    stopped = []

    def stop(app_id):
        stopped.append(app_id)
        return {"verified": True, "app_id": app_id, "state": "STOPPED"}

    monkeypatch.setattr(t010_reuse, "stop_and_verify_app", stop)
    record = job.recover(finalize=True)
    assert stopped == ["ap-test"]
    assert record["termination"]["verified"] is True
    assert record["failed_before_campaign_state"] is True
    assert record["launched_workers"] is False


def test_cost_includes_aggregation_startup_overlap_and_shutdown():
    state = orch.initial_state(execution_git_sha=SHA, binding_sha256=BINDING)
    base = orch.accrued_cost(copy.deepcopy(state), now=state["started_at_unix"])
    with_aggregation = copy.deepcopy(state)
    with_aggregation["aggregation_call"] = {
        "function_call_id": "fc-agg",
        "assigned_at_unix": state["started_at_unix"],
    }
    now = state["started_at_unix"] + 600
    assert orch.accrued_cost(with_aggregation, now=now) > orch.accrued_cost(
        copy.deepcopy(state), now=now
    )
    with_calls = copy.deepcopy(state)
    with_calls["worker_calls_started"] = 3
    assert orch.accrued_cost(with_calls, now=now) > orch.accrued_cost(
        copy.deepcopy(state), now=now
    )
    components = with_calls["cost_components"]
    assert components["worker_seconds_including_startup_and_shutdown"] >= 3 * (
        orch.WORKER_STARTUP_ALLOWANCE_SECONDS + orch.WORKER_SHUTDOWN_ALLOWANCE_SECONDS
    )
    overlap = copy.deepcopy(state)
    start = state["started_at_unix"]
    overlap["owner_generation"] = 1
    overlap["orchestrators"] = [
        {"generation": 0, "started_at_unix": start, "finished_at_unix": start + 1000},
        {"generation": 1, "started_at_unix": start + 900},
    ]
    orch.accrued_cost(overlap, now=start + 1200)
    seconds = overlap["cost_components"][
        "orchestrator_seconds_including_overlap_and_shutdown"
    ]
    assert seconds >= 1000 + 300
    assert base >= 0


def test_pilot_runs_two_items_before_expanding_to_eight(tmp_path):
    state = _prepared(tmp_path)
    fake = FakeModal(tmp_path, finish_after=3)
    observed = []
    original_spawn = fake.spawn

    def spawn(item):
        observed.append((item["unit_id"], len(fake.calls)))
        return original_spawn(item)

    fake.spawn = spawn
    result = _run(tmp_path, state, fake)
    assert result["status"] == "complete"
    pilot = campaign.pilot_work_items()
    assert pilot[0] == campaign.SUPPLEMENT_ID
    assert len(pilot) == 2
    assert [unit for unit, _ in observed[:2]] == pilot
    assert result["pilot_complete"] is True
    assert result["max_active_workers"] == 8
    assert fake.peak == 8


def test_invalid_pilot_probe_stops_before_expansion(tmp_path):
    state = _prepared(tmp_path)
    fake = FakeModal(tmp_path)
    original = fake.poll

    def poll(call_id):
        status, value = original(call_id)
        unit_id = fake.calls[call_id]["unit_id"]
        if status == "done" and unit_id == campaign.SUPPLEMENT_ID:
            directory = campaign.unit_dir(tmp_path, unit_id)
            payload = json.loads((directory / "result.json").read_text())
            payload["genuine_residualized_logistic_probe"]["ci95_low"] = float("nan")
            for name in ("result.json", "completion.json"):
                (directory / name).unlink()
            campaign.write_unit_result(
                tmp_path,
                unit_id=unit_id,
                payload=payload,
                binding_sha256=BINDING,
                seconds=5.0,
                execution_git_sha=SHA,
                invocation_id=campaign.INVOCATION_ID,
                worker_id="worker",
            )
        return status, value

    fake.poll = poll
    result = _run(tmp_path, state, fake)
    assert result["status"] == "stopped_pilot_validation_failure"
    assert any("bootstrap interval" in item for item in result["pilot_problems"])
    units = [unit for unit in fake.spawned if unit != "__final_aggregation__"]
    assert set(units) <= set(campaign.pilot_work_items())


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"ok": False}, "success"),
        ({"auroc": float("nan")}, "AUROC"),
        ({"auroc": float("inf")}, "AUROC"),
        ({"ci95_high": None}, "bootstrap interval"),
        ({"ci95_low": 0.7, "ci95_high": 0.6}, "bootstrap interval"),
        ({"n_bootstrap": 100}, "bootstrap replicate"),
        ({"n_finite_scores": 3}, "coverage"),
        ({"fold_models": []}, "outer fold"),
        ({"oof_scores_sha256": "0" * 64}, "hash"),
        ({"uses_residualized_direction_projection": True}, "genuine"),
    ],
)
def test_invalid_genuine_probe_outputs_are_rejected(change, expected):
    probe = valid_probe()
    assert campaign.genuine_probe_problems(probe) == []
    probe.update(change)
    problems = campaign.genuine_probe_problems(probe)
    assert any(expected in problem for problem in problems)
    assert not campaign.genuine_probe_available(probe)


def test_incomplete_fold_coverage_is_rejected():
    probe = valid_probe()
    probe["fold_models"][2]["inner_folds"] = []
    assert any("inner folds" in item for item in campaign.genuine_probe_problems(probe))
    probe = valid_probe()
    probe["fold_models"][1]["n_test"] = 1
    assert any(
        "held-out fold rows" in item for item in campaign.genuine_probe_problems(probe)
    )
    probe = valid_probe()
    probe["oof_scores"][0] = float("nan")
    assert any("non-finite" in item for item in campaign.genuine_probe_problems(probe))


def test_aggregation_rejects_invalid_probe_and_reports_reason(tmp_path):
    campaign.import_r54_unit(
        R54 / "checkpoints" / f"chunk_{campaign.R54_UNIT_ID}.json", tmp_path
    )
    probe = valid_probe()
    probe["ci95_low"] = float("inf")
    campaign.write_unit_result(
        tmp_path,
        unit_id=campaign.SUPPLEMENT_ID,
        payload={
            "ok": True,
            "unit_id": campaign.R54_UNIT_ID,
            "source_checkpoint_sha256": campaign.R54_UNIT_SHA256,
            "accepted_statistics_recomputed": False,
            "genuine_residualized_logistic_probe": probe,
        },
        binding_sha256=BINDING,
        seconds=1.0,
        execution_git_sha=SHA,
        invocation_id=campaign.INVOCATION_ID,
        worker_id="worker",
    )
    status = campaign.aggregate_units(
        tmp_path, binding_sha256=BINDING, require_complete=False
    )
    assert status["complete"] is False
    assert (
        campaign.R54_UNIT_ID
        in status["missing_genuine_residualized_logistic_probe_unit_ids"]
    )
    assert any(
        "bootstrap interval" in item
        for item in status["invalid_genuine_residualized_logistic_probe_problems"][
            campaign.R54_UNIT_ID
        ]
    )


def test_scientific_seal_survives_later_lifecycle_updates(tmp_path):
    from routerinterp.representations.ipr03_r4.benchmark import (
        verify_artifact_seal,
        write_artifact_seal,
    )

    scientific = campaign.scientific_dir(tmp_path)
    campaign.import_r54_unit(
        R54 / "checkpoints" / f"chunk_{campaign.R54_UNIT_ID}.json", tmp_path
    )
    campaign.atomic_write_json(scientific / "summary.json", {"complete": True})
    write_artifact_seal(scientific)
    assert verify_artifact_seal(scientific)["seal_verified"] is True
    state = orch.initial_state(execution_git_sha=SHA, binding_sha256=BINDING)
    orch.save_state(tmp_path, state)
    state["status"] = "complete"
    orch.save_state(tmp_path, state)
    campaign.atomic_write_json(
        campaign.lifecycle_dir(tmp_path) / "assignments" / "later.json", {"x": 1}
    )
    assert verify_artifact_seal(scientific)["seal_verified"] is True
    sealed = json.loads((scientific / "artifact_seal.json").read_text())["sha256"]
    assert not any(name.startswith("lifecycle/") for name in sealed)
    assert orch.state_path(tmp_path).is_relative_to(campaign.lifecycle_dir(tmp_path))
    (scientific / "summary.json").write_text("{}")
    with pytest.raises(PreflightError):
        verify_artifact_seal(scientific)


def _mock_modal_cli(
    monkeypatch, job, *, apps, containers, volume_listing, volume_code=0
):
    def run(command, *args, **kwargs):
        command = list(command)
        if command[3:5] == ["app", "list"]:
            return subprocess.CompletedProcess(command, 0, json.dumps(apps), "")
        if command[3:5] == ["container", "list"]:
            return subprocess.CompletedProcess(command, 0, json.dumps(containers), "")
        if command[3:5] == ["volume", "ls"]:
            return subprocess.CompletedProcess(command, volume_code, volume_listing, "")
        raise AssertionError(f"unexpected command: {command}")

    monkeypatch.setattr(job.subprocess, "run", run)
    monkeypatch.setattr(
        job.subprocess,
        "check_output",
        lambda command, *args, **kwargs: run(command).stdout,
    )


def test_duplicate_running_worker_check_reports_current_state(monkeypatch):
    import modal_jobs.ipr03_r5_6_campaign as job

    _mock_modal_cli(
        monkeypatch,
        job,
        apps=[
            {
                "app_id": campaign.FAILED_R55_APP_ID,
                "state": "stopped",
                "tasks": "0",
            }
        ],
        containers=[],
        volume_listing="",
        volume_code=1,
    )
    result = job.duplicate_running_workers()
    assert result["ok"] is True, result

    _mock_modal_cli(
        monkeypatch,
        job,
        apps=[{"app_id": "ap-running", "state": "ephemeral (detached)", "tasks": "3"}],
        containers=[{"container_id": "ta-running"}],
        volume_listing="",
        volume_code=1,
    )
    blocked = job.duplicate_running_workers()
    assert blocked["ok"] is False
    assert blocked["running"]["apps"][0]["app_id"] == "ap-running"

    _mock_modal_cli(
        monkeypatch,
        job,
        apps=[],
        containers=[],
        volume_listing=f"ipr03_r5_6/cpu_statistical_analysis/{campaign.CAMPAIGN_ID}\n",
    )
    assert job.duplicate_running_workers()["ok"] is False
    result = blocked
    assert result["new_invocation_id"] == "IPR-03-R5_6-production-1"
    assert result["failed_r55_invocation_id"] == "IPR-03-R5_5-production-1"
    assert result["running"]["remote_output_exists"] is False
