"""T013-T016 deployment-recovery tests. No paid execution."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from modal_jobs.ipr03_a_gpu import packaged_pilot_inputs

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.continuation import (
    authenticate_recovery_0000,
    prepare_continuation_stage_ledger,
    preserve_historical_failures,
    record_descriptive_interim_analysis,
)
from routerinterp.representations.ipr03_a.identity import (
    canonical_invocations,
    recovery_invocations,
    require_canonical_invocation,
)
from routerinterp.representations.ipr03_a.lifecycle import (
    ProductionPilotBackend,
    launch_pilot_campaign,
    resume_monitor_without_relaunch,
)
from routerinterp.representations.ipr03_a.packaging import (
    construct_isolated_replica,
    isolated_replica_env,
    production_packaging_manifest,
    verify_isolated_replica,
    verify_production_package,
)
from routerinterp.representations.ipr03_a.spec import (
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
)
from routerinterp.representations.ipr03_a.supervise import (
    daemonize_supervisor,
    invocation_payloads,
    prepare_runtime_stage_ledger,
    supervise_exploratory_campaign,
)
from routerinterp.representations.ipr03_a.worker import run_path_c_worker

ORIGINAL_FAIL_CLOSEOUT = (
    repo_root() / "execution_records" / "ipr_03_a" / "production" / "closeout.json"
)
ORIGINAL_STAGE_LEDGER = (
    repo_root() / "execution_records" / "ipr_03_a" / "production" / "stage_ledger.json"
)


class _CountingBackend:
    contacted_modal = False

    def __init__(self) -> None:
        self.spawn_calls = 0

    def spawn(self, payload):
        del payload
        self.spawn_calls += 1
        return {"app_id": "ap-pilot", "function_call_id": "fc-pilot"}

    def poll_call(self, function_call_id: str, *, timeout_seconds=None):
        del function_call_id, timeout_seconds
        return {"ok": True, "stage": "exploratory_causal_pilot"}

    def volume_get(self, remote: str, dest: Path) -> dict:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.json").write_text(
            json.dumps(
                {"ok": True, "t013_started": False, "sealed_test_accessed": False}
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


def test_original_fail_integrity_and_spend_are_preserved() -> None:
    closeout = json.loads(ORIGINAL_FAIL_CLOSEOUT.read_text(encoding="utf-8"))
    ledger = json.loads(ORIGINAL_STAGE_LEDGER.read_text(encoding="utf-8"))
    assert closeout["outcome"] == "FAIL"
    assert closeout["measured_usd"] == pytest.approx(0.051539)
    assert closeout["automatic_relaunch"] is False
    invocation = ledger["campaigns"]["IPR-03-A-exploratory-pilot"]["invocations"][
        "IPR-03-A-exploratory-pilot-gpu_0000"
    ]
    assert invocation["status"] == "settled"
    assert invocation["settled_usd"] == pytest.approx(0.051539)
    assert PAID_EXECUTION_AUTHORIZED is True
    assert SEALED_TEST_ACCESSED is False


def test_production_manifest_packages_all_canonical_artifacts() -> None:
    manifest = production_packaging_manifest()
    paths = [item["path"] for item in manifest["files"]]
    assert manifest["n_canonical_manifest_files"] == 216
    assert (
        "execution_records/ipr_03_canonical_directions/canonical_manifest.json" in paths
    )
    assert "execution_records/ipr_03_canonical_directions/artifact_seal.json" in paths
    assert "execution_records/ipr_03_canonical_directions/artifact_lock.json" in paths
    canonical = [
        path
        for path in paths
        if path.startswith("execution_records/ipr_03_canonical_directions/")
    ]
    assert len(canonical) == 217
    assert "configs/authorizations.toml" not in paths
    assert all("test_sealed" not in path for path in paths)
    verified = verify_production_package()
    assert verified["ok"] is True
    packaged = {row[0] for row in packaged_pilot_inputs()}
    assert packaged == set(paths)


def test_missing_or_corrupt_artifact_is_rejected(tmp_path: Path) -> None:
    replica = tmp_path / "replica"
    construct_isolated_replica(replica)
    seal = replica / "execution_records/ipr_03_canonical_directions/artifact_seal.json"
    seal.unlink()
    with pytest.raises(PreflightError, match="missing|verification failed"):
        verify_production_package(replica)
    construct_isolated_replica(tmp_path / "replica-corrupt")
    target = (
        tmp_path
        / "replica-corrupt"
        / "execution_records/ipr_03_canonical_directions/artifact_lock.json"
    )
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(PreflightError, match="hash differs|size differs|verification"):
        verify_production_package(tmp_path / "replica-corrupt")


def test_replica_is_built_only_from_manifest_and_authenticates() -> None:
    replica = verify_isolated_replica()
    assert replica["ok"] is True
    assert replica["constructed_from_production_manifest"] is True
    assert replica["original_repository_fallback_prohibited"] is True
    assert replica["n_canonical_manifest_files"] == 216
    assert replica["executed_dependency_loading"] is True
    assert replica["sealed_test_absent"] is True


def test_replica_loads_when_editable_original_is_on_sys_path(tmp_path: Path) -> None:
    replica = tmp_path / "replica"
    construct_isolated_replica(replica)
    env = isolated_replica_env(replica, original_root=repo_root())
    import subprocess
    import sys

    wrapper = (
        "import runpy, sys\n"
        f"sys.path.append({str(repo_root() / 'src')!r})\n"
        "runpy.run_module("
        "'routerinterp.representations.ipr03_a.replica_load', run_name='__main__')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", wrapper],
        cwd=str(replica),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert '"ok": true' in completed.stdout


def test_replica_refuses_original_repository_fallback(tmp_path: Path) -> None:
    replica = tmp_path / "replica"
    construct_isolated_replica(replica)
    env = isolated_replica_env(replica, original_root=repo_root())
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root() / "src"), str(replica / "src")]
    )
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-m", "routerinterp.representations.ipr03_a.replica_load"],
        cwd=str(replica),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "original repository" in (completed.stderr + completed.stdout)


def test_production_worker_authenticates_before_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []

    def _verify(root=None):
        del root
        order.append("verify")
        return {"ok": True}

    def _directions(payload, root=None):
        del payload, root
        order.append("directions")
        return []

    def _prompts(payload, root=None):
        del payload, root
        order.append("prompts")
        return [
            {
                "record_id": f"ep-validation-desperation-{index}",
                "topic": "t",
                "text": "x",
                "text_sha256": "x",
            }
            for index in range(24)
        ]

    def _load(payload, fixture_model=None):
        del payload, fixture_model
        order.append("model")
        raise PreflightError("stop after observing load order")

    monkeypatch.setattr(
        "routerinterp.representations.ipr03_a.worker.verify_production_package",
        _verify,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_a.worker.require_production_directions",
        _directions,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_a.worker.authenticate_validation_prompts",
        _prompts,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_a.worker.load_path_c_model",
        _load,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_a.worker.require_paid_authorized",
        lambda: None,
    )
    with pytest.raises(PreflightError, match="load order"):
        run_path_c_worker(
            {
                "output_dir": str(tmp_path),
                "root": str(repo_root()),
                "model_path": "/models/moe_huginn/500b",
                "invocation_id": "IPR-03-A-exploratory-pilot-gpu_0000",
                "prompt_start": 0,
                "prompt_count": 4,
            },
            require_paid_authorization=False,
        )
    assert order[:4] == ["verify", "directions", "prompts", "model"]


def test_recovery_identities_are_distinct_and_ledger_is_preserved(
    tmp_path: Path,
) -> None:
    original = [row["invocation_id"] for row in canonical_invocations()]
    recovery = [row["invocation_id"] for row in recovery_invocations()]
    assert original != recovery
    assert set(original).isdisjoint(recovery)
    require_canonical_invocation(
        {
            "invocation_id": recovery[0],
            "prompt_start": 0,
            "prompt_count": 4,
        }
    )
    ledger_src = ORIGINAL_STAGE_LEDGER
    ledger = tmp_path / "stage_ledger.json"
    shutil.copy2(ledger_src, ledger)
    project = tmp_path / "project_ledger.json"
    backend = _CountingBackend()
    result = launch_pilot_campaign(
        payload={
            "invocation_id": recovery[0],
            "prompt_start": 0,
            "prompt_count": 4,
        },
        backend=backend,
        output_dir=tmp_path / "recovery",
        require_paid_authorization=False,
        require_clean_provenance=False,
        stage_ledger=ledger,
        project_ledger=project,
        settlement_wait_seconds=0.0,
    )
    assert result["ok"] is True
    preserved = json.loads(ledger.read_text(encoding="utf-8"))
    original_row = preserved["campaigns"]["IPR-03-A-exploratory-pilot"]["invocations"][
        "IPR-03-A-exploratory-pilot-gpu_0000"
    ]
    recovery_row = preserved["campaigns"]["IPR-03-A-exploratory-pilot"]["invocations"][
        recovery[0]
    ]
    assert original_row["settled_usd"] == pytest.approx(0.051539)
    assert original_row["status"] == "settled"
    assert recovery_row["status"] == "settled"
    with pytest.raises(PreflightError, match="already settled"):
        launch_pilot_campaign(
            payload={
                "invocation_id": "IPR-03-A-exploratory-pilot-gpu_0000",
                "prompt_start": 0,
                "prompt_count": 4,
            },
            backend=_CountingBackend(),
            output_dir=tmp_path / "reuse",
            require_paid_authorization=False,
            require_clean_provenance=False,
            stage_ledger=ledger,
            project_ledger=project,
            settlement_wait_seconds=0.0,
        )


def test_monitor_resume_does_not_spawn_replacement(tmp_path: Path) -> None:
    import subprocess

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    backend = _CountingBackend()
    (tmp_path / "launch_identity.json").write_text(
        json.dumps(
            {
                "app_id": "ap-pilot",
                "function_call_id": "fc-pilot",
                "invocation_id": "IPR-03-A-exploratory-pilot-recovery-gpu_0001",
                "git_commit_sha": sha,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "campaign_state.json").write_text(
        json.dumps({"status": "running", "app_id": "ap-pilot"}) + "\n",
        encoding="utf-8",
    )
    resumed = resume_monitor_without_relaunch(
        payload={
            "invocation_id": "IPR-03-A-exploratory-pilot-recovery-gpu_0001",
            "prompt_start": 4,
            "prompt_count": 4,
            "git_commit_sha": sha,
        },
        backend=backend,
        output_dir=tmp_path,
        require_paid_authorization=False,
        require_clean_provenance=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
        settlement_wait_seconds=0.0,
    )
    assert resumed["monitor_resumed"] is True
    assert resumed["relaunch"] is False
    assert resumed["spawned"] is False
    assert backend.spawn_calls == 0
    identity = json.loads(
        (tmp_path / "launch_identity.json").read_text(encoding="utf-8")
    )
    assert identity["git_commit_sha"] == sha
    assert resumed["retrieve"]["returncode"] == 0
    assert resumed["stop"]["verified_termination"] is True
    assert resumed["measured_usd"] == pytest.approx(0.12)
    assert (tmp_path / "billing.json").is_file()
    assert (tmp_path / "retrieve.json").is_file()
    assert (tmp_path / "stop_and_verify.json").is_file()


def test_supervisor_detach_starts_a_new_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class _Proc:
        pid = 4242

    def _popen(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return _Proc()

    monkeypatch.delenv("IPR03_A_SUPERVISOR_FOREGROUND", raising=False)
    monkeypatch.delenv("IPR03_A_SUPERVISOR_DETACHED", raising=False)
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_a.supervise.subprocess.Popen",
        _popen,
    )
    result = daemonize_supervisor(tmp_path)
    assert result is not None
    assert result["detached"] is True
    assert result["pid"] == 4242
    assert captured["kwargs"]["start_new_session"] is True
    assert (tmp_path / "campaign.pid").read_text(encoding="utf-8").strip() == "4242"
    identity = json.loads(
        (tmp_path / "supervisor_identity.json").read_text(encoding="utf-8")
    )
    assert identity["detached"] is True
    assert identity["start_new_session"] is True


def test_runtime_ledger_preserves_original_spend_without_mutating_tracked_tree(
    tmp_path: Path,
) -> None:
    original = ORIGINAL_STAGE_LEDGER.read_bytes()
    production = tmp_path / "execution_records" / "ipr_03_a" / "production"
    production.mkdir(parents=True)
    (production / "stage_ledger.json").write_bytes(original)
    runtime = prepare_runtime_stage_ledger(tmp_path)
    assert runtime != ORIGINAL_STAGE_LEDGER
    expected = (
        tmp_path / "execution_records" / "ipr_03_a" / "recovery" / "stage_ledger.json"
    )
    assert runtime == expected
    copied = json.loads(runtime.read_text(encoding="utf-8"))
    row = copied["campaigns"]["IPR-03-A-exploratory-pilot"]["invocations"][
        "IPR-03-A-exploratory-pilot-gpu_0000"
    ]
    assert row["settled_usd"] == pytest.approx(0.051539)
    assert ORIGINAL_STAGE_LEDGER.read_bytes() == original
    assert (production / "stage_ledger.json").read_bytes() == original


def test_supervisor_defaults_to_distinct_recovery_identities(tmp_path: Path) -> None:
    import subprocess

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with pytest.raises(PreflightError, match="paid execution"):
        supervise_exploratory_campaign(
            payload={"git_commit_sha": sha},
            output_dir=tmp_path,
            require_clean=False,
            require_ci=False,
            require_validation_prompts=False,
        )
    intent = json.loads((tmp_path / "launch_intent.json").read_text(encoding="utf-8"))
    assert intent["recovery"] is True
    assert intent["invocation_ids"] == [
        row["invocation_id"] for row in recovery_invocations()
    ]
    assert intent["original_fail_preserved"] is True
    plans = invocation_payloads(git_commit_sha=sha, recovery=True)
    assert plans[0]["invocation_id"] == "IPR-03-A-exploratory-pilot-recovery-gpu_0000"
    original_closeout = json.loads(ORIGINAL_FAIL_CLOSEOUT.read_text(encoding="utf-8"))
    assert original_closeout["outcome"] == "FAIL"
    assert original_closeout["measured_usd"] == pytest.approx(0.051539)


class _BillingSequenceBackend:
    contacted_modal = False

    def __init__(self, amounts: list[float]) -> None:
        self.amounts = list(amounts)
        self.spawn_calls = 0

    def spawn(self, payload):
        del payload
        self.spawn_calls += 1
        return {"app_id": "ap-hold", "function_call_id": "fc-hold"}

    def poll_call(self, function_call_id: str, *, timeout_seconds=None):
        del function_call_id, timeout_seconds
        return {"ok": True, "stage": "exploratory_causal_pilot"}

    def volume_get(self, remote: str, dest: Path) -> dict:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.json").write_text(
            json.dumps(
                {"ok": True, "t013_started": False, "sealed_test_accessed": False}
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
        amount = self.amounts.pop(0) if self.amounts else 0.99
        return {
            "measured_usd": amount,
            "measured_usd_decimal": f"{amount:.8f}",
            "app_id": app_id,
        }


def test_unstable_billing_is_a_settlement_hold_and_keeps_reservation(
    tmp_path: Path,
) -> None:
    backend = _BillingSequenceBackend([0.10 + 0.01 * index for index in range(20)])
    ledger = tmp_path / "stage_ledger.json"
    with pytest.raises(PreflightError, match="settlement is on hold"):
        launch_pilot_campaign(
            payload={
                "invocation_id": "IPR-03-A-exploratory-pilot-recovery-gpu_0001",
                "prompt_start": 4,
                "prompt_count": 4,
            },
            backend=backend,
            output_dir=tmp_path / "invocation",
            require_paid_authorization=False,
            require_clean_provenance=False,
            stage_ledger=ledger,
            project_ledger=tmp_path / "project_ledger.json",
            settlement_wait_seconds=0.0,
        )
    state = json.loads(
        (tmp_path / "invocation" / "campaign_state.json").read_text(encoding="utf-8")
    )
    held = json.loads(ledger.read_text(encoding="utf-8"))
    row = held["campaigns"]["IPR-03-A-exploratory-pilot"]["invocations"][
        "IPR-03-A-exploratory-pilot-recovery-gpu_0001"
    ]
    assert state["status"] == "settlement_hold"
    assert state["reservation_retained"] is True
    assert row["status"] == "reserved"
    assert row["settled_usd"] is None
    assert backend.spawn_calls == 1
    hold = json.loads(
        (tmp_path / "invocation" / "settlement_hold.json").read_text(encoding="utf-8")
    )
    assert hold["gpu_restarted"] is False
    assert hold["scientific_failure"] is False


def test_billing_rechecks_settle_after_observations_agree(tmp_path: Path) -> None:
    backend = _BillingSequenceBackend([0.10, 0.20, 0.30, 0.30, 0.30])
    result = launch_pilot_campaign(
        payload={
            "invocation_id": "IPR-03-A-exploratory-pilot-recovery-gpu_0001",
            "prompt_start": 4,
            "prompt_count": 4,
        },
        backend=backend,
        output_dir=tmp_path / "invocation",
        require_paid_authorization=False,
        require_clean_provenance=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
        settlement_wait_seconds=0.0,
    )
    assert result["ok"] is True
    ledger = json.loads((tmp_path / "stage_ledger.json").read_text(encoding="utf-8"))
    row = ledger["campaigns"]["IPR-03-A-exploratory-pilot"]["invocations"][
        "IPR-03-A-exploratory-pilot-recovery-gpu_0001"
    ]
    assert row["status"] == "settled"
    assert row["settled_usd"] == pytest.approx(0.30)
    settlement = json.loads(
        (tmp_path / "invocation" / "billing_settlement.json").read_text(
            encoding="utf-8"
        )
    )
    assert settlement["settled"] is True
    assert settlement["n_rechecks"] >= 3


def test_completed_recovery_0000_artifacts_match_archived_hashes() -> None:
    preserved = preserve_historical_failures()
    authenticated = authenticate_recovery_0000()
    interim = record_descriptive_interim_analysis()
    ledger = prepare_continuation_stage_ledger()
    assert preserved["original_fail_preserved"] is True
    assert preserved["incomplete_recovery_preserved"] is True
    assert authenticated["n_prompts"] == 4
    assert authenticated["n_forwards"] == 616
    assert authenticated["hashes_match"] is True
    assert interim["descriptive_interim_analysis_occurred"] is True
    assert interim["registered_h1_h2_h3_computed"] is False
    assert interim["design_modified_from_interim_findings"] is False
    runtime = json.loads(ledger.read_text(encoding="utf-8"))
    invocations = runtime["campaigns"]["IPR-03-A-exploratory-pilot"]["invocations"]
    accidental = invocations["IPR-03-A-exploratory-pilot-accidental-test-launch"]
    assert accidental["scientific_invocation"] is False
    assert accidental["settled_usd"] == pytest.approx(0.00142412)
    assert invocations["IPR-03-A-exploratory-pilot-gpu_0000"]["settled_usd"] == (
        pytest.approx(0.051539)
    )
    assert invocations["IPR-03-A-exploratory-pilot-recovery-gpu_0000"][
        "settled_usd"
    ] == pytest.approx(0.71398413)
    settled_total = 0.0
    for row in invocations.values():
        if row.get("settled_usd") is not None:
            settled_total += float(row["settled_usd"])
        else:
            settled_total += float(row["reserved_usd"])
    assert runtime["committed_usd"] == pytest.approx(settled_total)
    assert runtime["committed_usd"] >= 0.76694725 - 1e-12
    historical = json.loads(
        (
            Path("execution_records/ipr_03_a/recovery/historical_incomplete/stage_ledger.json")
        ).read_text(encoding="utf-8")
    )
    assert historical["committed_usd"] == pytest.approx(0.76552313)
    tracked_recovery = json.loads(
        Path("execution_records/ipr_03_a/recovery/stage_ledger.json").read_text(
            encoding="utf-8"
        )
    )
    assert tracked_recovery["committed_usd"] == pytest.approx(0.76552313)
    original = json.loads(ORIGINAL_STAGE_LEDGER.read_text(encoding="utf-8"))
    assert original["committed_usd"] == pytest.approx(0.051539)


def test_local_volume_commit_reloads_when_commit_requires_a_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Volume:
        def __init__(self) -> None:
            self.reloaded = False

        def commit(self) -> None:
            raise RuntimeError(
                "commit() can only be called on a mounted volume inside a container"
            )

        def reload(self) -> None:
            self.reloaded = True

    volume = _Volume()

    class _Modal:
        class Volume:
            @staticmethod
            def from_name(name: str, create_if_missing: bool = False) -> _Volume:
                del name, create_if_missing
                return volume

    monkeypatch.setitem(__import__("sys").modules, "modal", _Modal)
    result = ProductionPilotBackend().volume_commit()
    assert result["ok"] is True
    assert result["committed"] is True
    assert result["local_commit_called"] is False
    assert volume.reloaded is True
