"""IPR-03-R5.8 durable completion reconciliation tests."""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal
from routerinterp.representations.ipr03_r5 import (
    durable_authorization,
    durable_reconciliation,
    durable_units,
    parallel_campaign,
    preemption_authorization,
)

ROOT = Path(__file__).resolve().parents[1]
SHA = "b" * 40
R57_UNIT = "desperation_versus_primary_neutral__iter_0"
R57_RETURN = (
    ROOT
    / "execution_records/ipr_03_r5_7/lifecycle/IPR-03-R5_6-production"
    / "IPR-03-R5_7-production-1"
    / "worker_call_output_desperation_versus_primary_neutral__iter_0.json"
)
R57_RETRIEVED = (
    ROOT
    / "execution_records/ipr_03_r5_7/lifecycle/IPR-03-R5_6-production"
    / "IPR-03-R5_7-production-1/retrieved/IPR-03-R5_6-production"
)


@pytest.fixture
def recovered(tmp_path):
    output = tmp_path / "output"
    durable_reconciliation.import_preserved_results(output, root=ROOT)
    return output


def _state(output: Path):
    return durable_reconciliation.initialize_or_resume(
        output, execution_git_sha=SHA, generation=0, function_call_id="fc-orchestrator"
    )


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_unit(output: Path, unit_id: str, source_id: str) -> str:
    source = output / "scientific/units" / source_id
    if not source.is_dir():
        source = R57_RETRIEVED / "scientific/units" / source_id
    target = output / "scientific/units" / unit_id
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    for name in ("result.json", "completion.json", "runtime.json"):
        path = target / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        if data.get("unit_id") == source_id:
            data["unit_id"] = unit_id
        if name == "completion.json":
            data["result_path"] = f"scientific/units/{unit_id}/result.json"
        if name in {"result.json", "completion.json", "runtime.json"}:
            data["invocation_id"] = durable_reconciliation.INVOCATION_ID
            data["execution_git_sha"] = SHA
        path.write_text(json.dumps(data))
    completion = json.loads((target / "completion.json").read_text())
    completion["result_sha256"] = _digest(target / "result.json")
    (target / "completion.json").write_text(json.dumps(completion))
    return completion["result_sha256"]


def _stash_unit(output: Path, unit_id: str) -> Path:
    target = output / "scientific/units" / unit_id
    hidden = output.parent / "hidden" / unit_id
    hidden.parent.mkdir(parents=True, exist_ok=True)
    if hidden.exists():
        shutil.rmtree(hidden)
    shutil.move(str(target), str(hidden))
    return hidden


def _reveal(output: Path, unit_id: str, hidden: Path) -> None:
    target = output / "scientific/units" / unit_id
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(hidden, target)


class Clock:
    def __init__(self, start: float | None = None):
        self.now = time.time() if start is None else start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Harness:
    def __init__(self, output: Path, clock: Clock):
        self.output = output
        self.clock = clock
        self.spawned: list[dict] = []
        self.calls: dict[str, tuple[str, object]] = {}
        self.counter = 0
        self.reloads = 0
        self.on_sleep = None
        self.seal_visible = False

    def spawn(self, item):
        self.counter += 1
        call_id = f"fc-{self.counter:03d}"
        self.spawned.append({**item, "function_call_id": call_id})
        self.calls[call_id] = ("pending", None)
        return call_id

    def poll(self, call_id):
        return self.calls.get(call_id, ("pending", None))

    def reload(self):
        self.reloads += 1

    def spawned_count(self, unit_id: str) -> int:
        return [item["unit_id"] for item in self.spawned].count(unit_id)

    def call_for(self, state, unit_id):
        return state["active"][unit_id]["function_call_id"]

    def run(self, state, *, stop_after: int = 1, aggregation_complete=None):
        ticks = {"n": 0}

        def sleep(_seconds):
            ticks["n"] += 1
            self.clock.advance(_seconds)
            if self.on_sleep is not None:
                self.on_sleep(ticks["n"])
            if ticks["n"] >= stop_after:
                raise StopIteration

        try:
            result = durable_reconciliation.run_orchestration(
                self.output,
                state,
                spawn_worker=self.spawn,
                poll_worker=self.poll,
                spawn_successor=lambda item: "fc-successor",
                reload_volume=self.reload,
                commit_volume=lambda: None,
                generation_started=self.clock(),
                sleep=sleep,
                clock=self.clock,
                aggregation_complete=aggregation_complete,
            )
        except StopIteration:
            result = durable_reconciliation.load_state(self.output)
        return result


def _assert_disjoint(state):
    completed = set(state["completed"])
    pending = set(state["pending"])
    active = set(state["active"])
    failed = set(state["failed"])
    awaiting = set(state.get("awaiting_artifact_visibility") or {})
    groups = [completed, pending, active, failed, awaiting]
    for index, left in enumerate(groups):
        for right in groups[index + 1 :]:
            assert not (left & right), left & right
    assert state["state_consistency"]["disjoint"] is True


def test_new_invocation_and_proposed_ceiling():
    assert durable_reconciliation.INVOCATION_ID == "IPR-03-R5_8-production-1"
    assert durable_reconciliation.BASELINE_SHA == (
        "260fe0b21ae24548798c940eacd6f0d62555a175"
    )
    assert durable_reconciliation.REMOTE_OUTPUT.startswith("ipr03_r5_8/")
    assert durable_reconciliation.RECOVERY_CEILING_USD == 12.41553629
    total = (
        durable_reconciliation.R55_SETTLED_USD
        + durable_reconciliation.R56_SETTLED_USD
        + durable_reconciliation.R57_SETTLED_USD
        + durable_reconciliation.RECOVERY_CEILING_USD
    )
    assert total == pytest.approx(15.0, abs=1e-9)
    assert durable_reconciliation.ARTIFACT_VISIBILITY_TIMEOUT_SECONDS == 300.0


def test_owner_authorization_is_recorded_for_r58():
    auth = durable_authorization
    assert auth.OWNER_LAUNCH_AUTHORIZATION_RECORDED is True
    assert auth.RECOVERY_AUTHORIZED is False
    assert auth.RECOVERY_PAID_EXECUTION_AUTHORIZED is False
    record = json.loads(
        (
            ROOT / "execution_records/ipr_03_r5_8/prelaunch/owner_authorization.json"
        ).read_text()
    )
    assert record["authorized_by"] == "owner"
    assert record["authorized_additional_expenditure_usd"] == 12.41553629
    assert record["principal_scientist_prelaunch_review"] == "passed"
    assert record["invocation_id"] == durable_reconciliation.INVOCATION_ID


def test_r58_launch_requires_owner_authorization(monkeypatch):
    import modal_jobs.ipr03_r5_8_campaign as job

    monkeypatch.setattr(
        durable_authorization, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", False
    )
    assert preemption_authorization.RECOVERY_AUTHORIZED is False
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(durable_authorization.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(
        durable_authorization.CAMPAIGN_INVOCATION_ENV,
        durable_reconciliation.INVOCATION_ID,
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


def test_preserved_r57_artifacts_match_archived_hashes():
    record = durable_reconciliation.verify_preserved_source(ROOT)
    assert record["ok"] is True
    assert record["n_files"] == 278
    assert record["n_preserved_statistical_units"] == 54
    assert record["n_preserved_directories"] == 55
    assert record["supplement_preserved"] is True


def test_import_preserves_all_54_units_and_supplement(recovered):
    record = json.loads((recovered / "lifecycle/preserved_import.json").read_text())
    assert record["recomputed_preserved_results"] is False
    assert len(record["verified_units"]) == 55
    by_id = {item["unit_id"]: item for item in record["verified_units"]}
    assert by_id["fear_versus_other_affect__iter_0"]["result_sha256"] == (
        parallel_campaign.R54_UNIT_SHA256
    )
    assert "supplement__fear_versus_other_affect__iter_0" in by_id
    failed_unit = by_id[R57_UNIT]
    assert failed_unit["result_sha256"] == (
        "9110e082cd5ba5af9f13c7cbeadf5b9ffb941b2bb6667d5e195b1f156e2ff59f"
    )
    assert failed_unit["source_invocation_id"] == "IPR-03-R5_7-production-1"
    manifest = durable_reconciliation.load_preserved_manifest(ROOT)
    for item in manifest["files"]:
        assert _digest(recovered / item["relative_path"]) == item["sha256"]
    assert not (recovered / "lifecycle/assignments").exists()
    assert not (recovered / "lifecycle/orchestration/campaign_state.json").exists()


@pytest.mark.parametrize(
    "relative",
    [
        f"scientific/units/{R57_UNIT}/result.json",
        f"scientific/units/{R57_UNIT}/completion.json",
        "scientific/units/supplement__fear_versus_other_affect__iter_0/result.json",
        "scientific/units/desperation_versus_anxiety__iter_0/completion.json",
    ],
)
def test_corrupted_preserved_artifact_is_rejected(recovered, relative):
    path = recovered / relative
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(PreflightError):
        durable_reconciliation.import_preserved_results(recovered, root=ROOT)
    with pytest.raises(PreflightError):
        durable_reconciliation.outstanding_from_durable_results(recovered)


def test_outstanding_work_is_reconstructed_from_durable_results(recovered):
    stale = json.loads(
        (R57_RETRIEVED / "lifecycle/orchestration/campaign_state.json").read_text()
    )
    assert stale["status"] == "stopped_worker_failure"
    assert R57_UNIT in stale["failed"]
    assert R57_UNIT in stale["completed"]
    outstanding = durable_reconciliation.outstanding_from_durable_results(recovered)
    recorded = json.loads(
        (ROOT / "execution_records/ipr_03_r5_7/durable_unit_results.json").read_text()
    )
    assert len(outstanding) == 51
    assert sorted(outstanding) == sorted(recorded["outstanding_units"])
    assert R57_UNIT not in outstanding
    state = _state(recovered)
    assert len(state["pending"]) == 51
    assert R57_UNIT in state["completed"]
    assert state["failed"] == {}
    assert state["pilot_repeated"] is False


def test_actual_r57_failure_sequence_waits_for_delayed_visibility(recovered):
    returned = json.loads(R57_RETURN.read_text())
    assert returned["status"] == "done"
    assert returned["result"]["ok"] is True
    assert returned["result"]["unit_id"] == R57_UNIT
    state = json.loads(
        (R57_RETRIEVED / "lifecycle/orchestration/campaign_state.json").read_text()
    )
    assert "worker returned without a durable completion record" in state["stop_reason"]

    archived = R57_RETRIEVED / "scientific/units" / R57_UNIT / "result.json"
    assert _digest(archived) == returned["result"]["result_sha256"]

    clock = Clock()
    harness = Harness(recovered, clock)
    current = harness.run(_state(recovered), stop_after=1)
    # The archived R5.7 unit is preserved, so replay its return sequence on an
    # outstanding unit using the recorded successful function-call output.
    unit_id = next(iter(current["active"]))
    assert (
        unit_id in durable_reconciliation.outstanding_from_durable_results(recovered)
        or unit_id in current["active"]
    )
    call_id = harness.call_for(current, unit_id)
    digest = _write_unit(recovered, unit_id, R57_UNIT)
    hidden = _stash_unit(recovered, unit_id)
    replay = {
        **returned["result"],
        "unit_id": unit_id,
        "result_sha256": digest,
    }
    harness.calls[call_id] = (returned["status"], replay)

    current = harness.run(_state(recovered), stop_after=1)
    waiting = current["awaiting_artifact_visibility"][unit_id]
    assert waiting["state"] == "awaiting_artifact_visibility"
    assert waiting["expected_result_sha256"] == digest
    assert current["status"] == "running"
    assert unit_id not in current["failed"]
    assert unit_id not in current["completed"]
    assert unit_id not in current["pending"]
    assert unit_id not in current["active"]
    assert harness.spawned_count(unit_id) == 1
    assert len(current["active"]) == 8
    _assert_disjoint(current)
    persisted = json.loads(
        durable_reconciliation.visibility_record_path(recovered, unit_id).read_text()
    )
    assert persisted["state"] == "awaiting_artifact_visibility"
    assert harness.reloads > 0

    clock.advance(20)
    _reveal(recovered, unit_id, hidden)
    current = harness.run(_state(recovered), stop_after=1)
    assert unit_id in current["completed"]
    assert unit_id not in current["failed"]
    assert unit_id not in current["awaiting_artifact_visibility"]
    assert current["completed"][unit_id]["result_sha256"] == digest
    assert current["status"] == "running"
    assert harness.spawned_count(unit_id) == 1
    assert R57_UNIT in current["completed"]
    _assert_disjoint(current)
    assert len(durable_reconciliation.outstanding_from_durable_results(recovered)) == 50


def test_eventual_visibility_of_new_unit_is_validated(recovered):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = harness.run(_state(recovered), stop_after=1)
    unit_id = next(iter(state["active"]))
    call_id = harness.call_for(state, unit_id)
    hidden_source = "desperation_versus_anxiety__iter_1"
    digest = _write_unit(recovered, unit_id, hidden_source)
    hidden = _stash_unit(recovered, unit_id)
    harness.calls[call_id] = (
        "done",
        {
            "ok": True,
            "unit_id": unit_id,
            "result_sha256": digest,
            "recomputed": False,
        },
    )
    spawned = harness.spawned_count(unit_id)
    state = harness.run(_state(recovered), stop_after=1)
    assert unit_id in state["awaiting_artifact_visibility"]
    assert state["status"] == "running"
    assert harness.spawned_count(unit_id) == spawned

    clock.advance(45)
    _reveal(recovered, unit_id, hidden)
    state = harness.run(_state(recovered), stop_after=1)
    assert unit_id in state["completed"]
    assert unit_id not in state["awaiting_artifact_visibility"]
    assert unit_id not in state["failed"]
    assert state["completed"][unit_id]["result_sha256"] == digest
    assert harness.spawned_count(unit_id) == spawned
    record = json.loads(
        durable_reconciliation.visibility_record_path(recovered, unit_id).read_text()
    )
    assert record["state"] == "artifact_visible"
    _assert_disjoint(state)


def test_visibility_timeout_is_separate_from_scientific_failure(recovered):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = harness.run(_state(recovered), stop_after=1)
    unit_id = next(iter(state["active"]))
    call_id = harness.call_for(state, unit_id)
    digest = _write_unit(recovered, unit_id, "desperation_versus_anxiety__iter_1")
    _stash_unit(recovered, unit_id)
    harness.calls[call_id] = (
        "done",
        {"ok": True, "unit_id": unit_id, "result_sha256": digest},
    )
    state = harness.run(_state(recovered), stop_after=1)
    started = state["awaiting_artifact_visibility"][unit_id]["started_at_unix"]
    spawned = len(harness.spawned)
    clock.now = started + 299
    state = harness.run(_state(recovered), stop_after=1)
    assert state["status"] == "running"
    assert unit_id in state["awaiting_artifact_visibility"]

    for other, (status, _) in list(harness.calls.items()):
        if status == "pending":
            harness.calls[other] = ("failed", "Container terminated due to preemption")
    clock.now = started + 300
    state = harness.run(_state(recovered), stop_after=3)
    assert state["status"] == "stopped_artifact_visibility_timeout"
    assert state["artifact_visibility_timeouts"][unit_id]["failure_class"] == (
        "artifact_visibility_timeout"
    )
    assert unit_id not in state["failed"]
    assert unit_id not in state["completed"]
    assert harness.spawned_count(unit_id) == 1
    assert len(harness.spawned) == spawned
    _assert_disjoint(state)


@pytest.mark.parametrize("corruption", ["hash", "binding", "completion"])
def test_corrupted_artifact_after_successful_return_is_rejected(recovered, corruption):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = harness.run(_state(recovered), stop_after=1)
    unit_id = next(iter(state["active"]))
    call_id = harness.call_for(state, unit_id)
    digest = _write_unit(recovered, unit_id, "desperation_versus_anxiety__iter_1")
    hidden = _stash_unit(recovered, unit_id)
    returned_digest = digest
    if corruption == "hash":
        returned_digest = "0" * 64
    harness.calls[call_id] = (
        "done",
        {"ok": True, "unit_id": unit_id, "result_sha256": returned_digest},
    )
    state = harness.run(_state(recovered), stop_after=1)
    assert unit_id in state["awaiting_artifact_visibility"]
    _reveal(recovered, unit_id, hidden)
    directory = recovered / "scientific/units" / unit_id
    if corruption == "binding":
        completion = json.loads((directory / "completion.json").read_text())
        completion["binding_sha256"] = "0" * 64
        (directory / "completion.json").write_text(json.dumps(completion))
    if corruption == "completion":
        completion = json.loads((directory / "completion.json").read_text())
        completion["status"] = "failed"
        completion["ok"] = False
        (directory / "completion.json").write_text(json.dumps(completion))
    for other, (status, _) in list(harness.calls.items()):
        if status == "pending":
            harness.calls[other] = ("failed", "Container terminated due to preemption")
    spawned = harness.spawned_count(unit_id)
    state = harness.run(_state(recovered), stop_after=3)
    assert state["status"] == "stopped_checkpoint_corruption"
    assert unit_id not in state["completed"]
    assert harness.spawned_count(unit_id) == spawned


def test_restart_during_visibility_polling_keeps_deadline_and_does_not_reschedule(
    recovered,
):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = harness.run(_state(recovered), stop_after=1)
    unit_id = next(iter(state["active"]))
    call_id = harness.call_for(state, unit_id)
    digest = _write_unit(recovered, unit_id, "desperation_versus_anxiety__iter_1")
    hidden = _stash_unit(recovered, unit_id)
    harness.calls[call_id] = (
        "done",
        {"ok": True, "unit_id": unit_id, "result_sha256": digest},
    )
    state = harness.run(_state(recovered), stop_after=1)
    started = state["awaiting_artifact_visibility"][unit_id]["started_at_unix"]

    # Simulate loss of the in-memory state field while the visibility record remains.
    saved = durable_reconciliation.load_state(recovered)
    saved["awaiting_artifact_visibility"] = {}
    durable_reconciliation.save_state(recovered, saved)
    clock.advance(100)
    resumed = _state(recovered)
    assert resumed["initialization"] == "resumed_after_restart"
    resumed = harness.run(resumed, stop_after=1)
    assert resumed["awaiting_artifact_visibility"][unit_id]["started_at_unix"] == (
        started
    )
    assert harness.spawned_count(unit_id) == 1
    assert unit_id not in resumed["pending"]
    assert unit_id not in resumed["active"]

    clock.advance(30)
    _reveal(recovered, unit_id, hidden)
    resumed = harness.run(_state(recovered), stop_after=1)
    assert unit_id in resumed["completed"]
    assert harness.spawned_count(unit_id) == 1
    _assert_disjoint(resumed)


def test_concurrent_completions_with_delayed_visibility(recovered):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = harness.run(_state(recovered), stop_after=1)
    units = list(state["active"])[:3]
    hidden = {}
    digests = {}
    for unit_id in units:
        digests[unit_id] = _write_unit(
            recovered, unit_id, "desperation_versus_anxiety__iter_1"
        )
        hidden[unit_id] = _stash_unit(recovered, unit_id)
        harness.calls[harness.call_for(state, unit_id)] = (
            "done",
            {"ok": True, "unit_id": unit_id, "result_sha256": digests[unit_id]},
        )
    visible_now = list(state["active"])[3]
    visible_digest = _write_unit(
        recovered, visible_now, "desperation_versus_anxiety__iter_1"
    )
    harness.calls[harness.call_for(state, visible_now)] = (
        "done",
        {"ok": True, "unit_id": visible_now, "result_sha256": visible_digest},
    )
    state = harness.run(_state(recovered), stop_after=1)
    assert set(units) <= set(state["awaiting_artifact_visibility"])
    assert visible_now in state["completed"]
    assert state["status"] == "running"
    assert len(state["active"]) == 8
    for unit_id in units:
        assert harness.spawned_count(unit_id) == 1
    _assert_disjoint(state)

    clock.advance(20)
    _reveal(recovered, units[0], hidden[units[0]])
    state = harness.run(_state(recovered), stop_after=1)
    assert units[0] in state["completed"]
    assert units[1] in state["awaiting_artifact_visibility"]
    assert units[2] in state["awaiting_artifact_visibility"]

    clock.advance(20)
    _reveal(recovered, units[1], hidden[units[1]])
    _reveal(recovered, units[2], hidden[units[2]])
    state = harness.run(_state(recovered), stop_after=1)
    for unit_id in units:
        assert unit_id in state["completed"]
        assert state["completed"][unit_id]["result_sha256"] == digests[unit_id]
        assert harness.spawned_count(unit_id) == 1
    assert state["awaiting_artifact_visibility"] == {}
    assert state["failed"] == {}
    _assert_disjoint(state)


def _write_seal(output: Path) -> None:
    scientific = output / "scientific"
    summary = {
        "ok": True,
        "complete": True,
        "campaign_id": parallel_campaign.CAMPAIGN_ID,
        "execution_git_sha": SHA,
        "n_units": 105,
        "n_genuine_residualized_logistic_probes": 105,
        "r54_unit_sha256": parallel_campaign.R54_UNIT_SHA256,
        "binding_sha256": parallel_campaign.R54_BINDING_SHA256,
        "n_bootstrap": 2000,
        "n_permutations": 200,
    }
    (scientific / "summary.json").write_text(json.dumps(summary))
    (scientific / "pipeline.json").write_text(json.dumps({"ok": True}))
    (scientific / "genuine_residualized_logistic_probes.json").write_text(
        json.dumps({"n_units": 105})
    )
    (scientific / "artifact_lock.json").write_text(json.dumps({"ok": True}))
    write_artifact_seal(scientific)


def _finish_all_units(output: Path, state: dict) -> None:
    for unit_id in list(state["pending"]) + list(state["active"]):
        _write_unit(output, unit_id, "desperation_versus_anxiety__iter_1")


def test_delayed_aggregation_seal_visibility(recovered):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = _state(recovered)
    _finish_all_units(recovered, state)
    state = harness.run(state, stop_after=1)
    aggregation = [
        item
        for item in harness.spawned
        if item["unit_id"] == durable_reconciliation.AGGREGATION_ID
    ]
    assert len(aggregation) == 1
    call_id = aggregation[0]["function_call_id"]
    harness.calls[call_id] = (
        "done",
        {"ok": True, "complete": True, "artifact_seal_verified": True, "n_units": 105},
    )
    state = harness.run(_state(recovered), stop_after=1)
    waiting = state["aggregation_awaiting_artifact_visibility"]
    assert waiting["state"] == "awaiting_artifact_visibility"
    assert state["status"] == "running"
    assert not state.get("aggregation", {}).get("complete")
    assert (
        len(
            [
                item
                for item in harness.spawned
                if item["unit_id"] == durable_reconciliation.AGGREGATION_ID
            ]
        )
        == 1
    )

    clock.advance(40)
    _write_seal(recovered)
    state = harness.run(
        _state(recovered),
        stop_after=2,
        aggregation_complete=lambda: False,
    )
    assert state["status"] == "complete"
    assert state["aggregation"]["artifact_seal_verified"] is True
    assert state["aggregation"]["n_units"] == 105
    assert state["aggregation_awaiting_artifact_visibility"] is None
    assert (
        len(
            [
                item
                for item in harness.spawned
                if item["unit_id"] == durable_reconciliation.AGGREGATION_ID
            ]
        )
        == 1
    )


def test_aggregation_return_without_seal_times_out_separately(recovered):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = _state(recovered)
    _finish_all_units(recovered, state)
    state = harness.run(state, stop_after=1)
    call_id = next(
        item["function_call_id"]
        for item in harness.spawned
        if item["unit_id"] == durable_reconciliation.AGGREGATION_ID
    )
    harness.calls[call_id] = ("done", {"ok": True, "complete": True})
    state = harness.run(_state(recovered), stop_after=1)
    started = state["aggregation_awaiting_artifact_visibility"]["started_at_unix"]
    clock.now = started + 300
    state = harness.run(_state(recovered), stop_after=2)
    assert state["status"] == "stopped_artifact_visibility_timeout"
    aggregation_id = durable_reconciliation.AGGREGATION_ID
    assert state["artifact_visibility_timeouts"][aggregation_id]["failure_class"] == (
        "artifact_visibility_timeout"
    )
    assert state["status"] != "complete"


def test_corrupted_aggregation_seal_is_rejected(recovered):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = _state(recovered)
    _finish_all_units(recovered, state)
    state = harness.run(state, stop_after=1)
    _write_seal(recovered)
    summary = recovered / "scientific/summary.json"
    summary.write_text(summary.read_text() + " ")
    state = harness.run(_state(recovered), stop_after=2)
    assert state["status"] == "stopped_checkpoint_corruption"


def test_expenditure_accounts_for_results_discovered_before_polling(recovered):
    clock = Clock()
    harness = Harness(recovered, clock)
    state = harness.run(_state(recovered), stop_after=1)
    units = list(state["active"])
    assert len(units) == 8
    call_ids = {}
    for unit_id in units:
        call_ids[unit_id] = harness.call_for(state, unit_id)
        _write_unit(recovered, unit_id, "desperation_versus_anxiety__iter_1")
        runtime = recovered / "scientific/units" / unit_id / "runtime.json"
        data = json.loads(runtime.read_text()) if runtime.is_file() else {}
        assigned = state["active"][unit_id]["assigned_at_unix"]
        data["started_at_unix"] = assigned + 2
        data["finished_at_unix"] = assigned + 10
        data["unit_id"] = unit_id
        runtime.write_text(json.dumps(data))
    # Function calls remain pending, so completion is discovered from durable files.
    assert all(harness.calls[call_ids[unit_id]][0] == "pending" for unit_id in units)
    before = float(state.get("worker_container_seconds", 0.0))
    state = harness.run(_state(recovered), stop_after=1)
    for unit_id in units:
        assert unit_id in state["completed"]
        entry = state["worker_expenditure"][call_ids[unit_id]]
        assert entry["source"] == "durable_result_before_function_call_polling"
        assert entry["seconds"] == pytest.approx(10)
    assert state["worker_container_seconds"] - before == pytest.approx(8 * 10)
    accounted = list(state["accounted_calls"])
    state = harness.run(_state(recovered), stop_after=1)
    assert state["accounted_calls"] == accounted
    assert state["worker_container_seconds"] - before == pytest.approx(8 * 10)


def test_worker_restart_returns_preserved_result_without_recomputation(
    recovered, monkeypatch
):
    monkeypatch.setattr(
        durable_authorization, "require_recovery_authorized", lambda payload: None
    )

    def refuse(*args, **kwargs):
        raise AssertionError("preserved result was recomputed")

    monkeypatch.setattr(durable_units, "compute_unit", refuse)
    monkeypatch.setattr(durable_units, "load_inputs", refuse)
    before = {
        str(path.relative_to(recovered)): _digest(path)
        for path in (recovered / "scientific").rglob("*")
        if path.is_file()
    }
    result = durable_units.execute_assignment(
        {
            "unit_id": R57_UNIT,
            "worker_id": "r58-worker",
            "execution_git_sha": SHA,
            "campaign_id": parallel_campaign.CAMPAIGN_ID,
            "invocation_id": durable_reconciliation.INVOCATION_ID,
        },
        output_dir=recovered,
        function_call_id="fc-restarted",
    )
    assert result["recognized_existing_result"] is True
    assert result["recomputed"] is False
    after = {
        str(path.relative_to(recovered)): _digest(path)
        for path in (recovered / "scientific").rglob("*")
        if path.is_file()
    }
    assert after == before


def test_only_orchestrator_is_nonpreemptible():
    import modal
    import modal_jobs.ipr03_r5_8_campaign as job

    assert "nonpreemptible" in inspect.signature(modal.App.function).parameters
    compatibility = job.sdk_compatibility()
    assert compatibility["ok"] is True
    assert compatibility["modal_version"] == "1.7.0"
    assert job.ORCHESTRATOR_NONPREEMPTIBLE is True
    assert job.WORKER_NONPREEMPTIBLE is False
    assert parallel_campaign.N_WORKERS == 8
    assert durable_reconciliation.NONPREEMPTIBLE_PRICE_MULTIPLIER == 3.0


def test_remote_layout_imports_r58_job_and_packages_preserved_results(tmp_path):
    from modal_jobs.ipr03_r5_8_image import remote_layout

    remote_root = remote_layout(tmp_path / "isolated")
    assert (remote_root / "ipr03_r5_8_campaign.py").is_file()
    assert (remote_root / durable_reconciliation.PRESERVED_MANIFEST).is_file()
    code = r"""
import json, sys
import modal
modal.is_local = lambda: False
import importlib
module = importlib.import_module("ipr03_r5_8_campaign")
from routerinterp.representations.ipr03_r5 import durable_reconciliation
check = durable_reconciliation.verify_preserved_source()
print(json.dumps({
    "app": module.APP_NAME,
    "output": str(module.OUTPUT_DIR),
    "preserved": check,
    "image_module_imported": "modal_jobs.ipr03_r5_8_image" in sys.modules,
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
    assert result["preserved"]["n_preserved_statistical_units"] == 54
    assert result["image_module_imported"] is False
    assert "/ipr03_r5_8/" in result["output"]
    assert result["app"].endswith("durable-completion-reconciliation")
