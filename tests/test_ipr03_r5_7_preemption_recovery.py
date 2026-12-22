"""IPR-03-R5.7 preemption-resilient production completion tests."""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5 import (
    parallel_campaign,
    preemption_authorization,
    preemption_recovery,
    preemption_units,
)

ROOT = Path(__file__).resolve().parents[1]
SHA = "b" * 40


@pytest.fixture
def recovered(tmp_path):
    output = tmp_path / "output"
    preemption_recovery.import_preserved_results(output, root=ROOT)
    return output


def _state(output: Path):
    return preemption_recovery.initialize_or_resume(
        output, execution_git_sha=SHA, generation=0, function_call_id="fc-orchestrator"
    )


def _hashes(output: Path) -> dict[str, str]:
    return {
        str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((output / "scientific").rglob("*"))
        if path.is_file()
    }


def test_new_invocation_identity_preserves_historical_invocations():
    assert preemption_recovery.INVOCATION_ID == "IPR-03-R5_7-production-1"
    assert preemption_recovery.INVOCATION_ID not in {
        "IPR-03-R5_5-production-1",
        "IPR-03-R5_6-production-1",
    }
    assert preemption_recovery.REMOTE_OUTPUT.startswith("ipr03_r5_7/")
    assert preemption_recovery.PRESERVED_SOURCE_EXECUTION_SHA == (
        "a9e74480180572a8d66b997b278229b6a5bbe069"
    )
    assert preemption_recovery.BASELINE_SHA == (
        "24b10fd777599a95e8c803f9bf4dfa6606e14ed4"
    )


def test_additional_ceiling_preserves_original_cumulative_ceiling():
    total = (
        preemption_recovery.R55_SETTLED_USD
        + preemption_recovery.R56_SETTLED_USD
        + preemption_recovery.RECOVERY_CEILING_USD
    )
    assert preemption_recovery.RECOVERY_CEILING_USD == 13.28611446
    assert total == pytest.approx(15.0, abs=1e-9)


def test_owner_authorization_is_recorded_for_r57():
    auth = preemption_authorization
    assert auth.OWNER_LAUNCH_AUTHORIZATION_RECORDED is True
    assert auth.RECOVERY_AUTHORIZED is False
    assert auth.RECOVERY_PAID_EXECUTION_AUTHORIZED is False
    record = json.loads(
        (
            ROOT / "execution_records/ipr_03_r5_7/prelaunch/owner_authorization.json"
        ).read_text()
    )
    assert record["authorized_by"] == "owner"
    assert record["authorized_additional_expenditure_usd"] == 13.28611446
    assert record["principal_scientist_prelaunch_review"] == "passed"
    assert record["invocation_id"] == preemption_recovery.INVOCATION_ID


def test_paid_execution_requires_owner_authorization(monkeypatch):
    auth = preemption_authorization
    monkeypatch.setattr(auth, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", False)
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(auth.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CAMPAIGN_INVOCATION_ENV, preemption_recovery.INVOCATION_ID)
    with pytest.raises(PreflightError, match="owner authorization"):
        auth.require_recovery_authorized(
            {
                "campaign_id": parallel_campaign.CAMPAIGN_ID,
                "invocation_id": preemption_recovery.INVOCATION_ID,
            }
        )


def test_r56_authorization_remains_disabled():
    from routerinterp.representations.ipr03_r5 import parallel_authorization

    assert parallel_authorization.PARALLEL_CAMPAIGN_AUTHORIZED is False
    assert parallel_authorization.PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED is False


def test_preserved_sources_match_archived_hashes():
    record = preemption_recovery.verify_preserved_source(ROOT)
    assert record["ok"] is True
    assert record["n_preserved_statistical_units"] == 29
    assert record["n_preserved_directories"] == 30
    assert record["supplement_preserved"] is True


def test_import_preserves_bytes_bindings_and_provenance(recovered):
    record = json.loads((recovered / "lifecycle/preserved_import.json").read_text())
    assert record["recomputed_preserved_results"] is False
    assert len(record["verified_units"]) == 30
    by_id = {item["unit_id"]: item for item in record["verified_units"]}
    accepted = by_id["fear_versus_other_affect__iter_0"]
    assert accepted["result_sha256"] == parallel_campaign.R54_UNIT_SHA256
    assert accepted["source_invocation_id"] == "IPR-03-R5_3-production-1"
    new = by_id["desperation_versus_anxiety__iter_0"]
    assert new["source_invocation_id"] == "IPR-03-R5_6-production-1"
    assert new["source_execution_git_sha"] == (
        "a9e74480180572a8d66b997b278229b6a5bbe069"
    )
    assert new["binding_sha256"] == parallel_campaign.R54_BINDING_SHA256
    manifest = preemption_recovery.load_preserved_manifest(ROOT)
    for item in manifest["files"]:
        target = recovered / item["relative_path"]
        assert hashlib.sha256(target.read_bytes()).hexdigest() == item["sha256"]


@pytest.mark.parametrize(
    "relative",
    [
        "scientific/units/desperation_versus_fear__iter_2/result.json",
        "scientific/units/desperation_versus_fear__iter_2/completion.json",
        "scientific/units/supplement__fear_versus_other_affect__iter_0/result.json",
    ],
)
def test_corrupted_preserved_artifact_is_rejected_before_reuse(recovered, relative):
    path = recovered / relative
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(PreflightError):
        preemption_recovery.import_preserved_results(recovered, root=ROOT)
    with pytest.raises(PreflightError):
        preemption_recovery.outstanding_from_durable_results(recovered)


def test_changed_binding_is_rejected(recovered):
    path = (
        recovered / "scientific/units/fear_versus_other_affect__iter_3/completion.json"
    )
    completion = json.loads(path.read_text())
    completion["binding_sha256"] = "0" * 64
    path.write_text(json.dumps(completion))
    with pytest.raises(PreflightError, match="another workload"):
        preemption_recovery.verify_unit_artifacts(
            recovered, "fear_versus_other_affect__iter_3"
        )


def test_outstanding_work_comes_from_durable_results_not_stale_state(recovered):
    stale = json.loads(
        (
            ROOT / "execution_records/ipr_03_r5_6/lifecycle/IPR-03-R5_6-production/"
            "IPR-03-R5_6-production-1/retrieved/IPR-03-R5_6-production/"
            "lifecycle/orchestration/campaign_state.json"
        ).read_text()
    )
    assert len(stale["outstanding_unit_ids"]) == 84
    outstanding = preemption_recovery.outstanding_from_durable_results(recovered)
    assert len(outstanding) == 76
    for unit_id in stale["active"]:
        assert unit_id not in outstanding
    state = _state(recovered)
    assert len(state["pending"]) == 76
    assert state["phase"] == "parallel"
    assert state["pilot_complete"] is True
    assert state["pilot_repeated"] is False


def test_generation_zero_restart_resumes_existing_state(recovered):
    first = _state(recovered)
    before = _hashes(recovered)
    second = _state(recovered)
    assert first["initialization"] == "created"
    assert second["initialization"] == "resumed_after_restart"
    assert second["resume"] is True
    assert len(second["orchestrator_restarts"]) == 1
    assert _hashes(recovered) == before
    assert len(second["pending"]) == 76


def test_interrupted_import_can_be_repeated(tmp_path):
    output = tmp_path / "output"
    manifest = preemption_recovery.load_preserved_manifest(ROOT)
    item = manifest["files"][0]
    target = output / item["relative_path"]
    target.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / item["source_path"], target)
    record = preemption_recovery.import_preserved_results(output, root=ROOT)
    assert record["already_present_files"] == 1
    assert len(preemption_recovery.outstanding_from_durable_results(output)) == 76


class Harness:
    def __init__(self, output: Path):
        self.output = output
        self.spawned: list[dict] = []
        self.calls: dict[str, tuple[str, object]] = {}
        self.counter = 0
        self.interrupt_after_spawn: str | None = None
        self.interrupt_before_assignment: str | None = None

    def spawn(self, item):
        self.counter += 1
        call_id = f"fc-{self.counter:03d}"
        self.spawned.append({**item, "function_call_id": call_id})
        self.calls[call_id] = ("pending", None)
        if self.interrupt_after_spawn == item["unit_id"]:
            self.interrupt_after_spawn = None
            preemption_units.record_claim(
                self.output,
                unit_id=item["unit_id"],
                worker_id=item["worker_id"],
                function_call_id=call_id,
                kind=item.get("kind", "unit"),
                generation=0,
            )
            raise KeyboardInterrupt("interrupted after worker creation")
        return call_id

    def poll(self, call_id):
        return self.calls.get(call_id, ("pending", None))

    def run(self, state, *, stop_after: int = 1):
        ticks = {"n": 0}

        def sleep(_seconds):
            ticks["n"] += 1
            if ticks["n"] >= stop_after:
                raise StopIteration

        with pytest.raises(StopIteration):
            preemption_recovery.run_orchestration(
                self.output,
                state,
                spawn_worker=self.spawn,
                poll_worker=self.poll,
                spawn_successor=lambda item: "fc-successor",
                reload_volume=lambda: None,
                commit_volume=lambda: None,
                generation_started=__import__("time").time(),
                sleep=sleep,
            )
        return preemption_recovery.load_state(self.output)


def test_interruption_between_worker_creation_and_call_id_persistence(recovered):
    state = _state(recovered)
    harness = Harness(recovered)
    first_unit = state["pending"][0]
    harness.interrupt_after_spawn = first_unit
    with pytest.raises(KeyboardInterrupt):
        preemption_recovery.run_orchestration(
            recovered,
            state,
            spawn_worker=harness.spawn,
            poll_worker=harness.poll,
            spawn_successor=lambda item: "fc-successor",
            reload_volume=lambda: None,
            commit_volume=lambda: None,
            generation_started=__import__("time").time(),
            sleep=lambda _s: None,
        )
    assignment = json.loads(
        preemption_recovery.assignment_path(recovered, first_unit).read_text()
    )
    assert "function_call_id" not in assignment
    assert assignment["stage"] == "spawn_attempted"

    resumed = _state(recovered)
    harness.run(resumed)
    units = [item["unit_id"] for item in harness.spawned]
    assert units.count(first_unit) == 1
    assert len(units) == len(set(units))
    assert len(units) == 8
    state = preemption_recovery.load_state(recovered)
    assert state["active"][first_unit]["function_call_id"] == "fc-001"


def test_interruption_between_worker_creation_and_assignment_persistence(recovered):
    state = _state(recovered)
    harness = Harness(recovered)
    unit_id = state["pending"][3]
    preemption_units.record_claim(
        recovered,
        unit_id=unit_id,
        worker_id=f"r57-worker-created-{unit_id}",
        function_call_id="fc-created-before-assignment",
        kind="unit",
        generation=0,
    )
    assert not preemption_recovery.assignment_path(recovered, unit_id).exists()
    harness.calls["fc-created-before-assignment"] = ("pending", None)
    harness.run(_state(recovered))
    units = [item["unit_id"] for item in harness.spawned]
    assert unit_id not in units
    assert len(units) == len(set(units))
    assert len(units) + 1 == 8
    state = preemption_recovery.load_state(recovered)
    assert unit_id in state["recovered_assignments"]
    assert (
        state["active"][unit_id]["function_call_id"] == "fc-created-before-assignment"
    )


def test_completed_worker_result_is_recognized_after_restart(recovered):
    state = _state(recovered)
    harness = Harness(recovered)
    state = harness.run(state)
    unit_id = next(iter(state["active"]))
    source = recovered / "scientific/units/desperation_versus_anxiety__iter_1"
    target = recovered / "scientific/units" / unit_id
    shutil.copytree(source, target)
    for name in ("result.json", "completion.json"):
        path = target / name
        data = json.loads(path.read_text())
        if data.get("unit_id") == "desperation_versus_anxiety__iter_1":
            data["unit_id"] = unit_id
        if name == "completion.json":
            data["result_path"] = f"scientific/units/{unit_id}/result.json"
        path.write_text(json.dumps(data))
    completion = json.loads((target / "completion.json").read_text())
    completion["result_sha256"] = hashlib.sha256(
        (target / "result.json").read_bytes()
    ).hexdigest()
    (target / "completion.json").write_text(json.dumps(completion))
    call_id = state["active"][unit_id]["function_call_id"]
    harness.calls[call_id] = (
        "failed",
        "Container terminated due to preemption",
    )
    spawned_before = len(harness.spawned)
    state = harness.run(_state(recovered))
    assert unit_id in state["completed"]
    assert unit_id not in state["failed"]
    assert [item["unit_id"] for item in harness.spawned].count(unit_id) == 1
    assert len(harness.spawned) >= spawned_before


def test_scientific_failure_is_not_retried(recovered):
    state = _state(recovered)
    harness = Harness(recovered)
    state = harness.run(state)
    unit_id = next(iter(state["active"]))
    assignment = state["active"][unit_id]
    failure = recovered / "lifecycle/failures" / f"{unit_id}.json"
    failure.parent.mkdir(parents=True, exist_ok=True)
    failure.write_text(
        json.dumps(
            {
                "unit_id": unit_id,
                "worker_id": assignment["worker_id"],
                "failure_class": "scientific",
                "error": {"type": "PreflightError", "message": "computation failed"},
            }
        )
    )
    harness.calls[assignment["function_call_id"]] = ("failed", "PreflightError")
    for call_id, (status, value) in list(harness.calls.items()):
        if status == "pending" and call_id != assignment["function_call_id"]:
            harness.calls[call_id] = (
                "failed",
                "Container terminated due to preemption",
            )
    count = [item["unit_id"] for item in harness.spawned].count(unit_id)
    state = preemption_recovery.run_orchestration(
        recovered,
        _state(recovered),
        spawn_worker=harness.spawn,
        poll_worker=harness.poll,
        spawn_successor=lambda item: "fc-successor",
        reload_volume=lambda: None,
        commit_volume=lambda: None,
        generation_started=__import__("time").time(),
        sleep=lambda _s: None,
    )
    assert state["status"] == "stopped_worker_failure"
    assert state["failed"][unit_id]["failure_class"] == "scientific"
    assert [item["unit_id"] for item in harness.spawned].count(unit_id) == count


def test_infrastructure_interruption_is_distinguished_and_not_retried(recovered):
    state = _state(recovered)
    harness = Harness(recovered)
    state = harness.run(state)
    unit_id = next(iter(state["active"]))
    assignment = state["active"][unit_id]
    harness.calls[assignment["function_call_id"]] = (
        "failed",
        "Container terminated due to preemption",
    )
    for call_id, (status, value) in list(harness.calls.items()):
        if status == "pending":
            harness.calls[call_id] = (
                "failed",
                "Container terminated due to preemption",
            )
    state = preemption_recovery.run_orchestration(
        recovered,
        _state(recovered),
        spawn_worker=harness.spawn,
        poll_worker=harness.poll,
        spawn_successor=lambda item: "fc-successor",
        reload_volume=lambda: None,
        commit_volume=lambda: None,
        generation_started=__import__("time").time(),
        sleep=lambda _s: None,
    )
    assert state["status"] == "stopped_infrastructure_interruption"
    assert state["infrastructure_interruptions"][0]["failure_class"] == (
        "infrastructure"
    )
    assert unit_id not in state["failed"]
    assert [item["unit_id"] for item in harness.spawned].count(unit_id) == 1


def test_worker_restart_returns_completed_result_without_recomputation(
    recovered, monkeypatch
):
    monkeypatch.setattr(
        preemption_authorization,
        "require_recovery_authorized",
        lambda payload: None,
    )

    def refuse(*args, **kwargs):
        raise AssertionError("preserved result was recomputed")

    monkeypatch.setattr(preemption_units, "compute_unit", refuse)
    monkeypatch.setattr(preemption_units, "load_inputs", refuse)
    unit_id = "desperation_versus_anxiety__iter_0"
    before = _hashes(recovered)
    result = preemption_units.execute_assignment(
        {
            "unit_id": unit_id,
            "worker_id": "worker-0007-desperation_versus_anxiety__iter_0",
            "execution_git_sha": SHA,
            "campaign_id": parallel_campaign.CAMPAIGN_ID,
            "invocation_id": preemption_recovery.INVOCATION_ID,
        },
        output_dir=recovered,
        function_call_id="fc-restarted",
    )
    assert result["recognized_existing_result"] is True
    assert result["recomputed"] is False
    assert _hashes(recovered) == before


def test_only_orchestrator_is_nonpreemptible_and_sdk_supports_it():
    import modal
    import modal_jobs.ipr03_r5_7_campaign as job

    assert "nonpreemptible" in inspect.signature(modal.App.function).parameters
    compatibility = job.sdk_compatibility()
    assert compatibility["ok"] is True
    assert compatibility["modal_version"] == "1.7.0"
    assert job.ORCHESTRATOR_NONPREEMPTIBLE is True
    assert job.WORKER_NONPREEMPTIBLE is False
    source = (ROOT / "modal_jobs/ipr03_r5_7_campaign.py").read_text()
    assert source.count("nonpreemptible=ORCHESTRATOR_NONPREEMPTIBLE") == 1
    assert source.count("nonpreemptible=WORKER_NONPREEMPTIBLE") == 1


def test_orchestrator_cost_uses_threefold_multiplier():
    assert preemption_recovery.NONPREEMPTIBLE_PRICE_MULTIPLIER == 3.0
    assert preemption_recovery.ORCHESTRATOR_HOURLY_USD == pytest.approx(
        3.0 * preemption_recovery.ORCHESTRATOR_BASE_HOURLY_USD
    )
    state = {
        "orchestrators": [{"generation": 0, "started_at_unix": 0.0}],
        "owner_generation": 0,
        "worker_calls_started": 0,
    }
    cost = preemption_recovery.accrued_cost(state, now=3600.0)
    expected_seconds = 3600.0 + 60.0
    assert cost == pytest.approx(
        expected_seconds / 3600.0 * preemption_recovery.ORCHESTRATOR_HOURLY_USD
    )
    projection = preemption_recovery.project_cost(
        outstanding_units=76, seconds_per_unit=301.0, elapsed_cost_usd=0.0
    )
    assert projection["orchestrator_price_multiplier"] == 3.0
    assert projection["ceiling_usd"] == 13.28611446


def test_remote_layout_imports_r57_job_and_packages_preserved_results(tmp_path):
    from modal_jobs.ipr03_r5_7_image import remote_layout

    remote_root = remote_layout(tmp_path / "isolated")
    assert (remote_root / "ipr03_r5_7_campaign.py").is_file()
    assert (remote_root / preemption_recovery.PRESERVED_MANIFEST).is_file()
    code = r"""
import json, sys
import modal
modal.is_local = lambda: False
import importlib
module = importlib.import_module("ipr03_r5_7_campaign")
from routerinterp.representations.ipr03_r5 import preemption_recovery
check = preemption_recovery.verify_preserved_source()
print(json.dumps({
    "app": module.APP_NAME,
    "output": str(module.OUTPUT_DIR),
    "preserved": check,
    "image_module_imported": "modal_jobs.ipr03_r5_7_image" in sys.modules,
}))
"""
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "PYTHONPATH": f"{remote_root / 'src'}:{remote_root}",
        "ROUTERINTERP_ROOT": str(remote_root),
        "MODAL_IS_REMOTE": "1",
    }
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
    assert result["preserved"]["ok"] is True
    assert result["image_module_imported"] is False
    assert "/ipr03_r5_7/" in result["output"]
    assert result["app"].endswith("preemption-resilient-production-completion")


def test_launch_refuses_without_owner_authorization(monkeypatch):
    import modal_jobs.ipr03_r5_7_campaign as job

    monkeypatch.setattr(
        preemption_authorization, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", False
    )
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(preemption_authorization.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(
        preemption_authorization.CAMPAIGN_INVOCATION_ENV,
        preemption_recovery.INVOCATION_ID,
    )
    before = (
        sorted(path.name for path in job.LIFECYCLE_DIR.iterdir())
        if job.LIFECYCLE_DIR.exists()
        else None
    )
    with pytest.raises(PreflightError, match="owner authorization"):
        job.launch()
    after = (
        sorted(path.name for path in job.LIFECYCLE_DIR.iterdir())
        if job.LIFECYCLE_DIR.exists()
        else None
    )
    assert after == before
