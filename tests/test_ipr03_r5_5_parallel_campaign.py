"""IPR-03-R5.5 parallel CPU production campaign pre-launch checks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5 import parallel_authorization as auth
from routerinterp.representations.ipr03_r5 import parallel_campaign as campaign
from routerinterp.representations.ipr03_r5 import parallel_orchestration as orch
from routerinterp.representations.ipr03_r5.aggregation import frozen_unit_ids

ROOT = Path(__file__).resolve().parents[1]
R54 = (
    ROOT / "execution_records/ipr_03_r5_4/lifecycle/cpu_statistical_analysis/"
    "IPR-03-R5_3-production/IPR-03-R5_3-production-1/retrieved/"
    "IPR-03-R5_3-production"
)
SHA = "a" * 40
BINDING = campaign.R54_BINDING_SHA256


def _synthetic_inputs(seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    cats = [
        "desperation",
        "relaxation",
        "calmness",
        "frustration",
        "anxiety",
        "fear",
        "neutral",
    ]
    records = []
    for category in cats:
        for i in range(12):
            records.append(
                {
                    "research_category": category,
                    "topic": f"topic_{i % 6}",
                    "record_id": f"{category}-{i}",
                    "session": "synth_discovery",
                    "partition": "discovery",
                }
            )
    features = rng.normal(size=(len(records), 24))
    for i, record in enumerate(records):
        if record["research_category"] == "fear":
            features[i, :4] += 1.0
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    texts = []
    for i, record in enumerate(records):
        chosen = rng.choice(words, size=30, replace=True)
        texts.append(" ".join([record["research_category"], *chosen, f"tail{i % 4}"]))
    return {
        "records": records,
        "texts": texts,
        "topics": [record["topic"] for record in records],
        "features": features,
        "lengths": np.asarray([len(text.split()) for text in texts], dtype=float),
    }


def _enable(monkeypatch):
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_AUTHORIZED", True)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", True)
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(auth.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CAMPAIGN_INVOCATION_ENV, campaign.INVOCATION_ID)


def _payload(**extra):
    return {
        "campaign_id": campaign.CAMPAIGN_ID,
        "invocation_id": campaign.INVOCATION_ID,
        **extra,
    }


def _write_unit(root: Path, unit_id: str, payload: dict | None = None, seconds=10.0):
    return campaign.write_unit_result(
        root,
        unit_id=unit_id,
        payload=payload or {"ok": True, "unit_id": unit_id},
        binding_sha256=BINDING,
        seconds=seconds,
        execution_git_sha=SHA,
        invocation_id=campaign.INVOCATION_ID,
        worker_id=f"worker-{unit_id}",
    )


def valid_probe() -> dict:
    import hashlib

    scores = [0.1 * (i % 10) for i in range(10)]
    folds = []
    for fold in range(5):
        folds.append(
            {
                "fold": fold,
                "estimator": "l2_logistic_regression",
                "n_train": 8,
                "n_test": 2,
                "outer_train_test_index_overlap": 0,
                "outer_train_test_topic_overlap": [],
                "nuisance_fit_scope": "outer_training_rows",
                "inner_folds": [
                    {
                        "overlap_with_inner_validation": 0,
                        "nuisance_fit_scope": "inner_training_rows",
                    }
                ],
            }
        )
    return {
        "ok": True,
        "computed": True,
        "status": "computed",
        "method": "nested_tfidf_pc_activation_residualized_logistic_probe",
        "genuine_residualized_logistic_probe": True,
        "result_kind": "genuine_residualized_logistic_probe",
        "uses_residualized_direction_projection": False,
        "estimator": "l2_logistic_regression",
        "topic_grouped_cross_validation": True,
        "fold_local_nuisance_fitting": True,
        "fold_local_preprocessing": True,
        "nuisance_fit_train_only": True,
        "auroc": 0.5,
        "ci95_low": 0.4,
        "ci95_high": 0.6,
        "n_bootstrap": 2000,
        "oof_scores": scores,
        "oof_scores_sha256": hashlib.sha256(
            np.ascontiguousarray(np.asarray(scores, dtype=np.float64)).tobytes()
        ).hexdigest(),
        "n_finite_scores": len(scores),
        "fold_models": folds,
        "n_outer_folds": 5,
        "selected_c": [1.0] * 5,
    }


class FakeModal:
    """Deterministic stand-in for spawned Modal calls."""

    def __init__(self, root: Path, *, finish_after: int = 1, fail: set | None = None):
        self.root = root
        self.finish_after = finish_after
        self.fail = fail or set()
        self.calls: dict[str, dict] = {}
        self.polls: dict[str, int] = {}
        self.spawned: list[str] = []
        self.successors: list[dict] = []
        self.peak = 0
        self.running = 0

    def spawn(self, item):
        call_id = f"fc-{len(self.calls):04d}"
        self.calls[call_id] = dict(item)
        self.spawned.append(item["unit_id"])
        self.polls[call_id] = 0
        if item.get("kind") != "final_aggregation":
            self.running += 1
            self.peak = max(self.peak, self.running)
        return call_id

    def poll(self, call_id):
        self.polls[call_id] += 1
        item = self.calls[call_id]
        if self.polls[call_id] < self.finish_after:
            return "pending", None
        unit_id = item["unit_id"]
        if item.get("kind") == "final_aggregation":
            return "done", {"complete": True, "ok": True}
        if unit_id in self.fail:
            self.running -= 1
            return "failed", "simulated worker failure"
        if not (campaign.unit_dir(self.root, unit_id) / "completion.json").is_file():
            probe = valid_probe()
            payload = {"ok": True, "unit_id": unit_id}
            if unit_id == campaign.SUPPLEMENT_ID:
                payload.update(
                    {
                        "unit_id": campaign.R54_UNIT_ID,
                        "source_checkpoint_sha256": campaign.R54_UNIT_SHA256,
                        "accepted_statistics_recomputed": False,
                        "genuine_residualized_logistic_probe": probe,
                    }
                )
            else:
                payload["genuine_residualized_logistic_probe"] = probe
            _write_unit(self.root, unit_id, payload, seconds=20.0)
        self.running -= 1
        return "done", {"ok": True, "unit_id": unit_id}

    def successor(self, item):
        self.successors.append(dict(item))
        return f"fc-successor-{item['generation']}"


def _prepared(root: Path) -> dict:
    campaign.import_r54_unit(
        R54 / "checkpoints" / f"chunk_{campaign.R54_UNIT_ID}.json", root
    )
    return orch.initial_state(execution_git_sha=SHA, binding_sha256=BINDING)


def _run(
    root,
    state,
    fake,
    *,
    clock=None,
    handoff=orch.HANDOFF_AFTER_SECONDS,
    started=0,
    caller_generation=None,
):
    ticks = {"t": 0.0}

    def default_clock():
        ticks["t"] += 1.0
        return ticks["t"]

    return orch.run_orchestration(
        root,
        state,
        spawn_worker=fake.spawn,
        poll_worker=fake.poll,
        spawn_successor=fake.successor,
        reload_volume=lambda: None,
        commit_volume=lambda: None,
        aggregate=lambda: {"complete": True},
        generation_started=started,
        clock=clock or default_clock,
        sleep=lambda _seconds: None,
        handoff_after_seconds=handoff,
        caller_generation=caller_generation,
    )


def test_workload_has_104_remaining_units_and_one_supplement():
    items = campaign.work_items()
    frozen = frozen_unit_ids()
    assert len(frozen) == 105
    assert len(items) == 105
    assert items[0] == campaign.SUPPLEMENT_ID
    assert campaign.R54_UNIT_ID not in items
    assert sorted(items[1:]) == sorted(
        unit for unit in frozen if unit != campaign.R54_UNIT_ID
    )
    assert len(set(items)) == len(items)
    assert len({uid.rsplit("__iter_", 1)[0] for uid in frozen}) == 15
    assert {uid.rsplit("__iter_", 1)[1] for uid in frozen} == {
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "7",
    }


def test_campaign_identity_excludes_invocation_execution_sha(tmp_path):
    identity = campaign.scientific_campaign_identity(
        campaign_id=campaign.CAMPAIGN_ID, binding_sha256=BINDING
    )
    assert "execution_git_sha" not in json.dumps(identity)
    campaign.bind_campaign(
        tmp_path,
        identity=identity,
        invocation_id=campaign.INVOCATION_ID,
        execution_git_sha="1" * 40,
    )
    record = campaign.bind_campaign(
        tmp_path,
        identity=identity,
        invocation_id=campaign.INVOCATION_ID,
        execution_git_sha="2" * 40,
        generation=1,
    )
    assert record["execution_git_sha"] == "2" * 40
    stored = json.loads(
        (campaign.scientific_dir(tmp_path) / "campaign_identity.json").read_text()
    )
    assert stored == identity
    first = json.loads(
        (
            campaign.lifecycle_dir(tmp_path)
            / "invocations"
            / f"{campaign.INVOCATION_ID}__generation_000.json"
        ).read_text()
    )
    assert first["execution_git_sha"] == "1" * 40
    changed = campaign.scientific_campaign_identity(
        campaign_id=campaign.CAMPAIGN_ID, binding_sha256="f" * 64
    )
    with pytest.raises(PreflightError, match="scientific binding"):
        campaign.bind_campaign(
            tmp_path,
            identity=changed,
            invocation_id=campaign.INVOCATION_ID,
            execution_git_sha="3" * 40,
        )


def test_r54_checkpoint_compatibility_and_byte_identical_import(tmp_path):
    previous = json.loads((R54 / "campaign_identity.json").read_text())
    compatibility = campaign.r54_identity_compatible(previous)
    assert compatibility["compatible"] is True
    assert compatibility["r54_execution_git_sha"] == campaign.R54_EXECUTION_SHA
    source = R54 / "checkpoints" / f"chunk_{campaign.R54_UNIT_ID}.json"
    imported = campaign.import_r54_unit(source, tmp_path)
    target = campaign.unit_dir(tmp_path, campaign.R54_UNIT_ID) / "result.json"
    assert target.read_bytes() == source.read_bytes()
    assert campaign.file_digest(target) == campaign.R54_UNIT_SHA256
    assert imported["imported_without_recomputation"] is True
    assert campaign.file_digest(source) == campaign.R54_UNIT_SHA256
    incompatible = json.loads(json.dumps(previous))
    incompatible["scientific_binding"]["n_bootstrap"] = 100
    with pytest.raises(PreflightError, match="incompatible"):
        campaign.r54_identity_compatible(incompatible)


def test_changed_r54_checkpoint_is_refused(tmp_path):
    source = tmp_path / "changed.json"
    source.write_bytes(
        (R54 / "checkpoints" / f"chunk_{campaign.R54_UNIT_ID}.json").read_bytes() + b" "
    )
    with pytest.raises(PreflightError, match="accepted hash"):
        campaign.import_r54_unit(source, tmp_path / "out")


def test_duplicate_completion_and_corruption_are_detected(tmp_path):
    unit = frozen_unit_ids()[1]
    _write_unit(tmp_path, unit)
    with pytest.raises(PreflightError, match="duplicate"):
        _write_unit(tmp_path, unit)
    loaded = campaign.load_completed_unit(tmp_path, unit, binding_sha256=BINDING)
    assert loaded is not None
    with pytest.raises(PreflightError, match="another workload"):
        campaign.load_completed_unit(tmp_path, unit, binding_sha256="0" * 64)
    (campaign.unit_dir(tmp_path, unit) / "result.json").write_text("{}")
    with pytest.raises(PreflightError, match="content-hash"):
        campaign.load_completed_unit(tmp_path, unit, binding_sha256=BINDING)


def test_result_without_completion_record_is_corruption(tmp_path):
    unit = frozen_unit_ids()[2]
    directory = campaign.unit_dir(tmp_path, unit)
    directory.mkdir(parents=True)
    (directory / "result.json").write_text('{"ok": true}')
    with pytest.raises(PreflightError, match="without a completion"):
        campaign.load_completed_unit(tmp_path, unit, binding_sha256=BINDING)


def test_genuine_probe_is_logistic_regression_with_fold_local_nuisance_fitting():
    from routerinterp.representations.ipr03_r1.contrasts import contrast_mask
    from routerinterp.representations.ipr03_r5.residualized_logistic_probe import (
        nested_residualized_logistic_probe,
    )

    data = _synthetic_inputs()
    include, labels = contrast_mask(data["records"], "fear_versus_other_affect")
    idx = np.where(include)[0]
    probe = nested_residualized_logistic_probe(
        features=data["features"][idx],
        labels=labels[idx],
        topics=[data["topics"][i] for i in idx],
        texts=[data["texts"][i] for i in idx],
        n_bootstrap=2000,
    )
    assert campaign.genuine_probe_available(probe)
    assert probe["ok"] is True
    assert probe["method"] == "nested_tfidf_pc_activation_residualized_logistic_probe"
    assert probe["topic_grouped_cross_validation"] is True
    assert probe["n_bootstrap"] == 2000
    for fold in probe["fold_models"]:
        assert fold["estimator"] == "l2_logistic_regression"
        assert fold["outer_train_test_index_overlap"] == 0
        assert fold["outer_train_test_topic_overlap"] == []
        assert fold["nuisance_fit_scope"] == "outer_training_rows"
        assert fold["inner_folds"]
        for inner in fold["inner_folds"]:
            assert inner["overlap_with_inner_validation"] == 0
            assert inner["nuisance_fit_scope"] == "inner_training_rows"
            assert (
                inner["nuisance_fit_index_sha256"] != inner["validation_index_sha256"]
            )
    direction_proxy = {
        "auroc": probe["auroc"],
        "result_kind": "residualized_direction_score_proxy",
        "genuine_residualized_logistic_probe": False,
    }
    assert not campaign.genuine_probe_available(direction_proxy)


def test_inner_nuisance_fit_ignores_inner_validation_text(monkeypatch):
    from routerinterp.representations.ipr03_r5 import residualized_logistic_probe as rlp

    data = _synthetic_inputs()
    seen = []
    original = rlp.residualize_features_tfidf_pcs

    def spy(features, texts, train_idx, test_idx, *, n_pcs=8):
        seen.append((set(map(int, train_idx)), set(map(int, test_idx))))
        return original(features, texts, train_idx, test_idx, n_pcs=n_pcs)

    monkeypatch.setattr(rlp, "residualize_features_tfidf_pcs", spy)
    n = len(data["records"])
    labels = np.asarray([i % 2 for i in range(n)])
    rlp.nested_residualized_logistic_probe(
        features=data["features"],
        labels=labels,
        topics=data["topics"],
        texts=data["texts"],
        n_bootstrap=10,
    )
    assert seen
    for train, test in seen:
        assert not train & test


def test_sequential_and_parallel_unit_statistics_are_equivalent():
    from routerinterp.representations.ipr03_r1.spec import STAT_PINS
    from routerinterp.representations.ipr03_r2.nine_contrast import run_single_contrast
    from routerinterp.representations.ipr03_r5 import parallel_units

    data = _synthetic_inputs()
    unit_id = "fear_versus_other_affect__iter_1"
    sequential = run_single_contrast(
        contrast="fear_versus_other_affect",
        features=data["features"],
        records=data["records"],
        texts=data["texts"],
        topics=data["topics"],
        lengths=data["lengths"],
        n_bootstrap=campaign.N_BOOTSTRAP,
        n_permutations=campaign.N_PERMUTATIONS,
        permutation_seed=STAT_PINS["permutation_seed"] + 1000,
    )
    inputs = {
        "records": data["records"],
        "texts": data["texts"],
        "topics": data["topics"],
        "lengths": data["lengths"],
        "features_by_iter": {1: data["features"]},
        "binding": {"binding_sha256": BINDING},
    }
    parallel = parallel_units.compute_unit(inputs, unit_id)
    for key in (
        "unit_id",
        "iteration",
        "binding_sha256",
        "execution_git_sha",
        "invocation_id",
        "campaign_id",
        "worker_id",
        "genuine_residualized_logistic_probe",
    ):
        parallel.pop(key, None)
    expected = json.loads(json.dumps(sequential, default=str))
    expected.pop("genuine_residualized_logistic_probe", None)
    assert json.loads(json.dumps(parallel, default=str)) == expected
    assert sequential["genuine_residualized_logistic_probe"]["status"] == "not_computed"


def test_parallel_unit_adds_genuine_probe_with_production_bootstrap():
    from routerinterp.representations.ipr03_r5 import parallel_units

    data = _synthetic_inputs()
    inputs = {
        "records": data["records"],
        "texts": data["texts"],
        "topics": data["topics"],
        "lengths": data["lengths"],
        "features_by_iter": {2: data["features"]},
        "binding": {"binding_sha256": BINDING},
    }
    result = parallel_units.compute_unit(inputs, "fear_versus_other_affect__iter_2")
    probe = result["genuine_residualized_logistic_probe"]
    assert campaign.genuine_probe_available(probe)
    assert probe["n_bootstrap"] == 2000
    assert result["stat_pins"]["n_bootstrap"] == 2000
    assert result["residualized_probe"]["result_kind"] == (
        "residualized_direction_score_proxy"
    )
    assert probe["oof_scores"] != result["residualized_probe"]["oof_scores"]


def test_orchestration_completes_all_units_with_eight_workers(tmp_path):
    state = _prepared(tmp_path)
    fake = FakeModal(tmp_path, finish_after=2)
    result = _run(tmp_path, state, fake)
    assert result["status"] == "complete"
    assert fake.peak == campaign.N_WORKERS
    assert result["max_active_workers"] == 8
    units = [unit for unit in fake.spawned if unit != "__final_aggregation__"]
    assert sorted(units) == sorted(campaign.work_items())
    assert len(units) == len(set(units))
    assignments = sorted(
        path.stem
        for path in (campaign.lifecycle_dir(tmp_path) / "assignments").iterdir()
    )
    assert assignments == sorted(campaign.work_items())
    aggregation = campaign.aggregate_units(tmp_path, binding_sha256=BINDING)
    assert aggregation["complete"] is True
    assert aggregation["n_completed_units"] == 105
    assert aggregation["n_genuine_residualized_logistic_probes"] == 105
    assert aggregation["r54_unit_unchanged"] is True
    assert aggregation["duplicate_unit_ids"] == []


def test_aggregation_is_independent_of_completion_order(tmp_path):
    outputs = []
    for order in (campaign.work_items(), list(reversed(campaign.work_items()))):
        root = tmp_path / f"order_{len(outputs)}"
        campaign.import_r54_unit(
            R54 / "checkpoints" / f"chunk_{campaign.R54_UNIT_ID}.json", root
        )
        fake = FakeModal(root)
        for unit in order:
            fake.calls["fc"] = {"unit_id": unit, "kind": "unit"}
            fake.polls["fc"] = 0
            fake.poll("fc")
        status = campaign.aggregate_units(root, binding_sha256=BINDING)
        outputs.append(
            (
                status["completed_unit_ids"],
                status["unit_sha256"],
                sorted(status["genuine_probes"]),
            )
        )
    assert outputs[0] == outputs[1]
    assert outputs[0][0] == frozen_unit_ids()


def test_worker_failure_stops_without_retry(tmp_path):
    state = _prepared(tmp_path)
    failed = campaign.work_items()[1]
    fake = FakeModal(tmp_path, fail={failed})
    result = _run(tmp_path, state, fake)
    assert result["status"] == "stopped_worker_failure"
    assert failed in result["failed"]
    assert result["failed"][failed]["automatic_retry"] is False
    assert fake.spawned.count(failed) == 1
    assert not result["active"]
    assert (campaign.unit_dir(tmp_path, campaign.R54_UNIT_ID) / "result.json").is_file()


def test_handoff_transfers_ownership_and_successor_adopts_active_calls(tmp_path):
    state = _prepared(tmp_path)
    fake = FakeModal(tmp_path, finish_after=50)
    result = _run(tmp_path, state, fake, handoff=12.0)
    assert result["handed_off"] is True
    assert fake.successors == [{"generation": 1, "handoff_from": 0}]
    stored = orch.load_state(tmp_path)
    assert stored["owner_generation"] == 1
    active_before = dict(stored["active"])
    assert len(active_before) == campaign.PILOT_CONCURRENCY
    with pytest.raises(PreflightError, match="does not own"):
        _run(tmp_path, dict(stored), fake, caller_generation=0)

    fake.finish_after = 1
    successor = _run(tmp_path, stored, fake, caller_generation=1)
    assert successor["status"] == "complete"
    units = [unit for unit in fake.spawned if unit != "__final_aggregation__"]
    assert len(units) == len(set(units)) == 105
    for unit_id in active_before:
        assert units.count(unit_id) == 1


def test_interruption_preserves_completed_units_and_refuses_duplicate_assignment(
    tmp_path,
):
    state = _prepared(tmp_path)
    done = campaign.work_items()[3]
    _write_unit(tmp_path, done, {"ok": True, "unit_id": done})
    fake = FakeModal(tmp_path)
    result = _run(tmp_path, state, fake)
    assert result["status"] == "complete"
    assert done not in fake.spawned

    root = tmp_path / "duplicate"
    state = _prepared(root)
    unit = campaign.work_items()[0]
    (campaign.lifecycle_dir(root) / "assignments").mkdir(parents=True)
    (campaign.lifecycle_dir(root) / "assignments" / f"{unit}.json").write_text("{}")
    fake = FakeModal(root)
    result = _run(root, state, fake)
    assert result["status"] == "stopped_duplicate_assignment"
    assert unit not in fake.spawned


def test_checkpoint_corruption_stops_orchestration(tmp_path):
    state = _prepared(tmp_path)
    unit = campaign.work_items()[2]
    _write_unit(tmp_path, unit)
    (campaign.unit_dir(tmp_path, unit) / "result.json").write_text('{"ok": true}')
    fake = FakeModal(tmp_path)
    result = _run(tmp_path, state, fake)
    assert result["status"] == "stopped_checkpoint_corruption"
    assert fake.spawned == []


def test_budget_exhaustion_stops_new_assignments(tmp_path):
    state = _prepared(tmp_path)
    state["worker_container_seconds"] = (
        campaign.CAMPAIGN_CEILING_USD / campaign.WORKER_HOURLY_USD * 3600.0
    )
    fake = FakeModal(tmp_path)
    result = _run(tmp_path, state, fake)
    assert result["status"] == "stopped_budget"
    assert fake.spawned == []
    assert len(result["outstanding_unit_ids"]) == 105


def test_budget_threshold_cancels_active_workers(tmp_path):
    state = _prepared(tmp_path)
    fake = FakeModal(tmp_path, finish_after=1000)
    cancelled = []
    ticks = {"t": 0.0}

    def clock():
        ticks["t"] += 30.0
        return ticks["t"]

    state["worker_container_seconds"] = (
        (campaign.CAMPAIGN_CEILING_USD - 0.4) / campaign.WORKER_HOURLY_USD * 3600.0
    )

    def cancel(call_id):
        cancelled.append(call_id)
        fake.fail.add(fake.calls[call_id]["unit_id"])
        fake.finish_after = 1

    result = orch.run_orchestration(
        tmp_path,
        state,
        spawn_worker=fake.spawn,
        poll_worker=fake.poll,
        spawn_successor=fake.successor,
        reload_volume=lambda: None,
        commit_volume=lambda: None,
        aggregate=lambda: {"complete": True},
        generation_started=0.0,
        clock=clock,
        sleep=lambda _seconds: None,
        cancel_worker=cancel,
    )
    assert result["status"] == "stopped_budget"
    assert cancelled
    assert result["budget_cancellation"] is True
    assert not result["active"]
    assert all(item.get("cancelled_for_budget") for item in result["failed"].values())
    assert fake.spawned.count(campaign.SUPPLEMENT_ID) <= 1


def test_budget_limits_concurrency_when_remaining_budget_is_small():
    unit_cost = campaign.R54_UNIT_SECONDS / 3600 * campaign.WORKER_HOURLY_USD
    assert (
        campaign.observed_concurrency_limit(
            configured=8,
            remaining_budget_usd=15.0,
            seconds_per_unit=campaign.R54_UNIT_SECONDS,
        )
        == 8
    )
    assert (
        campaign.observed_concurrency_limit(
            configured=8,
            remaining_budget_usd=unit_cost * 3.5,
            seconds_per_unit=campaign.R54_UNIT_SECONDS,
        )
        == 3
    )
    assert (
        campaign.observed_concurrency_limit(
            configured=8,
            remaining_budget_usd=unit_cost * 0.5,
            seconds_per_unit=campaign.R54_UNIT_SECONDS,
        )
        == 0
    )


def test_campaign_reservation_enforces_cumulative_ceilings(tmp_path):
    from routerinterp.representations.ipr03_r5.campaign import (
        reserve_parallel_campaign,
    )

    ledger = tmp_path / "cpu_statistical_analysis.json"
    shutil.copy(
        ROOT
        / "execution_records/ipr_03_r5_4/ledger/stage_ledger_after_reconciliation.json",
        ledger,
    )
    with pytest.raises(PreflightError, match="campaign ceiling"):
        reserve_parallel_campaign(
            campaign_id=campaign.CAMPAIGN_ID,
            invocation_id=campaign.INVOCATION_ID,
            reservation_usd=15.01,
            campaign_ceiling_usd=15.0,
            ledger_dir=tmp_path,
        )
    reserved = reserve_parallel_campaign(
        campaign_id=campaign.CAMPAIGN_ID,
        invocation_id=campaign.INVOCATION_ID,
        reservation_usd=15.0,
        campaign_ceiling_usd=15.0,
        ledger_dir=tmp_path,
    )
    assert reserved["reserved_usd"] == "15.0"
    with pytest.raises(PreflightError, match="already exists"):
        reserve_parallel_campaign(
            campaign_id=campaign.CAMPAIGN_ID,
            invocation_id=campaign.INVOCATION_ID,
            reservation_usd=1.0,
            campaign_ceiling_usd=15.0,
            ledger_dir=tmp_path,
        )
    with pytest.raises(PreflightError, match="stage ceiling"):
        reserve_parallel_campaign(
            campaign_id="other-campaign",
            invocation_id="other-invocation",
            reservation_usd=10.0,
            campaign_ceiling_usd=15.0,
            ledger_dir=tmp_path,
        )
    recorded = json.loads(ledger.read_text())
    assert (
        recorded["campaigns"]["IPR-03-R5_3-production"]["invocations"][
            "IPR-03-R5_3-production-1"
        ]["settled_usd"]
        == "0.11898158"
    )


def test_parallel_authorization_path_and_scope(monkeypatch):
    from routerinterp.representations.ipr03_r4.lifecycle import _authorize

    _enable(monkeypatch)
    auth.require_parallel_campaign_authorized(_payload())
    _authorize("parallel_campaign")
    with pytest.raises(PreflightError):
        auth.require_parallel_campaign_authorized(
            _payload(invocation_id="IPR-03-R5_5-production-2")
        )
    with pytest.raises(PreflightError, match="2,000"):
        auth.require_parallel_campaign_authorized(_payload(n_bootstrap=100))
    with pytest.raises(PreflightError, match="200"):
        auth.require_parallel_campaign_authorized(_payload(n_permutations=10))
    with pytest.raises(PreflightError, match="eight"):
        auth.require_parallel_campaign_authorized(_payload(n_workers=4))
    monkeypatch.setenv(auth.CAMPAIGN_INVOCATION_ENV, "other")
    with pytest.raises(PreflightError):
        _authorize("parallel_campaign")


def test_parallel_authorization_is_disabled_after_the_failed_invocation(monkeypatch):
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_AUTHORIZED", False)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED", False)
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv(auth.CAMPAIGN_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CAMPAIGN_INVOCATION_ENV, campaign.INVOCATION_ID)
    with pytest.raises(PreflightError):
        auth.require_parallel_campaign_authorized(
            {
                "campaign_id": campaign.CAMPAIGN_ID,
                "invocation_id": campaign.INVOCATION_ID,
            }
        )


def test_remote_module_import_does_not_require_local_image_inputs(
    tmp_path, monkeypatch
):
    import importlib.util

    import modal

    remote_root = tmp_path / "root"
    shutil.copytree(ROOT / "src" / "routerinterp", remote_root / "src" / "routerinterp")
    shutil.copy(
        ROOT / "modal_jobs" / "ipr03_r5_5_campaign.py",
        remote_root / "ipr03_r5_5_campaign.py",
    )
    monkeypatch.setattr(modal, "is_local", lambda: False)
    monkeypatch.syspath_prepend(str(remote_root / "src"))
    spec = importlib.util.spec_from_file_location(
        "ipr03_r5_5_campaign_remote", remote_root / "ipr03_r5_5_campaign.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.campaign_worker is not None
    assert module.campaign_orchestrator is not None
    assert not (tmp_path / "src").exists()


def test_disabled_parallel_authorization_refuses(monkeypatch):
    _enable(monkeypatch)
    monkeypatch.setattr(auth, "PARALLEL_CAMPAIGN_PAID_EXECUTION_AUTHORIZED", False)
    with pytest.raises(PreflightError):
        auth.require_parallel_campaign_authorized(_payload())


def test_unrelated_execution_stages_remain_prohibited(monkeypatch):
    monkeypatch.setattr(auth, "OWNER_LAUNCH_AUTHORIZATION_RECORDED", True)
    import modal_jobs.ipr03_r5_stages as stages

    from routerinterp.representations.ipr03_r4.lifecycle import _authorize
    from routerinterp.representations.ipr03_r4.spec import (
        CPU_ANALYSIS_AUTHORIZED,
        GPU_ENGINEERING_AUTHORIZED,
        HARDWARE_BENCHMARK_AUTHORIZED,
        PAID_EXECUTION_AUTHORIZED,
    )
    from routerinterp.representations.ipr03_r5.production_authorization import (
        FIRST_PRODUCTION_CHUNK_AUTHORIZED,
    )

    _enable(monkeypatch)
    assert not any(
        (
            CPU_ANALYSIS_AUTHORIZED,
            GPU_ENGINEERING_AUTHORIZED,
            HARDWARE_BENCHMARK_AUTHORIZED,
            PAID_EXECUTION_AUTHORIZED,
            FIRST_PRODUCTION_CHUNK_AUTHORIZED,
        )
    )
    for stage in stages.STAGES:
        with pytest.raises(PreflightError):
            stages.require_stage_authorized(stage)
    for kind in ("cpu", "gpu", "cpu_benchmark", "gpu_benchmark", "routing_audit"):
        with pytest.raises(PreflightError):
            _authorize(kind)
    for kind in ("calibration", "routing_reextraction"):
        with pytest.raises(PreflightError):
            _authorize(kind)


def test_modal_configuration_matches_authorization():
    sys.path.insert(0, str(ROOT))
    import modal_jobs.ipr03_r5_6_campaign as job

    assert job.campaign_worker is not None
    assert job.campaign_orchestrator is not None
    assert job.N_WORKERS == 8
    assert campaign.WORKER_CPU == 8.0
    assert campaign.WORKER_MEMORY_MIB == 32768
    assert campaign.WORKER_TIMEOUT_SECONDS == 7200
    assert campaign.CAMPAIGN_CEILING_USD == 14.99957818
    source = (ROOT / "modal_jobs/ipr03_r5_6_campaign.py").read_text()
    assert source.count("retries=0") == 2
    assert "max_containers=N_WORKERS" in source
    assert "app.run(detach=True)" not in source
    assert "open_detached_app_context(app)" in source
    record = auth.authorization_record()
    assert record["automatic_retries"] == 0
    assert record["detached"] is True
    assert record["proposed_remaining_expenditure_ceiling_usd"] == 14.99957818
    assert record["explicit_owner_authorization_required_before_launch"] is True


def test_worker_refuses_unassigned_and_duplicate_work(tmp_path, monkeypatch):
    from routerinterp.representations.ipr03_r5 import parallel_units

    _enable(monkeypatch)
    unit = campaign.work_items()[1]
    payload = _payload(unit_id=unit, worker_id="worker-a", execution_git_sha=SHA)
    with pytest.raises(PreflightError, match="no persisted assignment"):
        parallel_units.execute_assignment(payload, output_dir=tmp_path)
    (campaign.lifecycle_dir(tmp_path) / "assignments").mkdir(parents=True)
    (campaign.lifecycle_dir(tmp_path) / "assignments" / f"{unit}.json").write_text(
        json.dumps({"unit_id": unit, "worker_id": "worker-b"})
    )
    with pytest.raises(PreflightError, match="another worker"):
        parallel_units.execute_assignment(payload, output_dir=tmp_path)
    (campaign.lifecycle_dir(tmp_path) / "assignments" / f"{unit}.json").write_text(
        json.dumps({"unit_id": unit, "worker_id": "worker-a"})
    )
    _write_unit(tmp_path, unit)
    with pytest.raises(PreflightError, match="duplicate refused"):
        parallel_units.execute_assignment(payload, output_dir=tmp_path)
    failure = json.loads(
        (campaign.lifecycle_dir(tmp_path) / "failures" / f"{unit}.json").read_text()
    )
    assert failure["automatic_retry"] is False


def test_packaged_runtime_loads_production_inputs_without_git(tmp_path):
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    env = {
        **os.environ,
        "PATH": str(empty_bin),
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
        "ROUTERINTERP_ROOT": str(ROOT),
    }
    assert shutil.which("git", path=str(empty_bin)) is None
    code = (
        "import json, shutil\n"
        "assert shutil.which('git') is None\n"
        "from routerinterp.representations.ipr03_r5.parallel_units import load_inputs\n"
        "inputs = load_inputs()\n"
        "print(json.dumps({'binding': inputs['binding']['binding_sha256'],"
        " 'iterations': sorted(inputs['features_by_iter'])}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded["binding"] == campaign.R54_BINDING_SHA256
    assert loaded["iterations"] == [0, 1, 2, 3, 4, 5, 7]

    import modal_jobs.ipr03_r5_6_campaign as job
    from modal_jobs.ipr03_r5_stages import image_contents

    packaged = {item["local"] for item in image_contents()}
    assert "src" in packaged
    assert not any(item.startswith(".git") for item in packaged)
    assert job.IMAGE is not None
