"""IPR-03-R5.3 runtime compatibility, failure sealing, recovery and calibration."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError

ROOT = Path(__file__).resolve().parents[1]
TRACE_COPY = Path("/tmp/ipr03_r5_volume/T012-B-routing-extraction-pilot")


def _packaged_layout(destination: Path) -> None:
    sys.path.insert(0, str(ROOT))
    from modal_jobs.ipr03_r5_stages import image_contents

    for item in image_contents():
        source = ROOT / item["local"]
        target = destination / item["remote"].removeprefix("/root/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if item["kind"] == "directory":
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)


@pytest.mark.skipif(
    not TRACE_COPY.is_dir(),
    reason="downloaded routing traces are unavailable in this environment",
)
def test_production_stage_loaders_work_in_packaged_layout_without_git(tmp_path):
    layout = tmp_path / "root"
    layout.mkdir()
    _packaged_layout(layout)
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    output = tmp_path / "loaders.json"
    env = {
        "PATH": str(empty_bin),
        "HOME": str(tmp_path),
        "PYTHONPATH": f"{layout / 'src'}:{layout}",
        "ROUTERINTERP_ROOT": str(layout),
    }
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests/packaged_runtime_loaders.py"),
            str(layout),
            str(TRACE_COPY),
            str(output),
        ],
        cwd=layout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert report["git_on_path"] is False
    assert report["git_checkout_present"] is False
    assert report["committed_discovery_records"] == 840
    assert set(report["stages"]) == {
        "cpu_statistical_analysis",
        "gpu_engineering_validation",
        "routing_trace_audit",
        "cpu_production_statistics_calibration",
        "routing_reextraction",
    }
    assert all(stage["ok"] for stage in report["stages"].values())
    gpu = report["stages"]["gpu_engineering_validation"]
    assert gpu["matching_frozen_hashes"] == 120
    assert gpu["selection_matches_frozen"] is True
    assert gpu["selected_expert_id"] == 4


def test_committed_evidence_loader_does_not_call_git(monkeypatch):
    import subprocess as subprocess_module

    from routerinterp.representations.ipr03_r4 import integrity

    def refuse(*_args, **_kwargs):
        raise AssertionError("Git must not be called")

    monkeypatch.setattr(subprocess_module, "check_output", refuse)
    monkeypatch.setattr(subprocess_module, "run", refuse)
    integrity.load_committed_discovery_evidence.cache_clear()
    evidence = integrity.load_committed_discovery_evidence()
    assert len(evidence) == 840
    assert all(
        row["partition"] == "discovery" and row["pool"] == "primary"
        for row in evidence.values()
    )


def test_manifest_authentication_rejects_modified_evidence(tmp_path):
    layout = tmp_path / "root"
    layout.mkdir()
    _packaged_layout(layout)
    target = next(
        (layout / "execution_records/t010_b_r1/artifacts/extraction/primary").glob(
            "ep-discovery-*.json"
        )
    )
    target.write_bytes(target.read_bytes() + b"\n")
    from routerinterp.representations.ipr03_r4.benchmark import (
        load_manifest_authenticated_evidence,
    )

    with pytest.raises(PreflightError, match="hash mismatch"):
        load_manifest_authenticated_evidence(layout)


def test_production_integrity_accepts_packaged_inputs_and_rejects_override():
    from routerinterp.representations.ipr03_r2.cpu_worker import (
        _packaged_production_inputs,
    )
    from routerinterp.representations.ipr03_r4.integrity import verify_input_integrity

    payload = _packaged_production_inputs()
    assert verify_input_integrity(payload)["ok"] is True
    changed = {**payload, "expected_category_count": 1}
    with pytest.raises(PreflightError, match="category count cannot be overridden"):
        verify_input_integrity(changed)


def test_failure_artifacts_are_written_and_sealed(tmp_path):
    from routerinterp.representations.ipr03_r4.benchmark import verify_artifact_seal
    from routerinterp.representations.ipr03_r5.failure_artifacts import (
        seal_failure_artifacts,
    )

    (tmp_path / "campaign_identity.json").write_text("{}\n")
    status = seal_failure_artifacts(
        tmp_path,
        PreflightError("cannot list committed discovery evidence"),
        stage="routing_trace_audit",
        payload={"campaign_id": "campaign", "invocation_id": "invocation"},
    )
    assert status["failure_written"] is True
    assert status["seal_written"] is True
    failure = json.loads((tmp_path / "failures/worker_failure.json").read_text())
    assert failure["ok"] is False
    assert failure["invocation_id"] == "invocation"
    assert verify_artifact_seal(tmp_path)["seal_verified"] is True


def test_failure_sealing_does_not_replace_original_exception(tmp_path, monkeypatch):
    from routerinterp.representations.ipr03_r4 import benchmark
    from routerinterp.representations.ipr03_r5.failure_artifacts import (
        sealed_stage_worker,
    )

    def broken_seal(_directory):
        raise OSError("seal unavailable")

    monkeypatch.setattr(benchmark, "write_artifact_seal", broken_seal)

    @sealed_stage_worker("cpu_production_statistics_calibration")
    def worker(payload):
        raise PreflightError("original worker failure")

    with pytest.raises(PreflightError, match="original worker failure"):
        worker({"output_dir": str(tmp_path)})
    assert (tmp_path / "failures/worker_failure.json").is_file()


def test_stage_worker_failure_is_sealed(tmp_path):
    sys.path.insert(0, str(ROOT))
    from modal_jobs import ipr03_r5_stages as stages

    from routerinterp.representations.ipr03_r4.benchmark import verify_artifact_seal

    with pytest.raises(PreflightError):
        stages.calibration_stage_worker(
            {
                "output_dir": str(tmp_path),
                "campaign_id": "cal",
                "invocation_id": "cal-1",
            }
        )
    failure = json.loads((tmp_path / "failures/worker_failure.json").read_text())
    assert "cancelled" in failure["error"]["message"]
    assert verify_artifact_seal(tmp_path)["seal_verified"] is True


class _Backend:
    def __init__(self, *, interrupt: bool = False):
        self.interrupt = interrupt
        self.stopped = []
        self.spawned = 0

    def spawn(self, _payload):
        self.spawned += 1
        raise AssertionError("recovery must not launch")

    def poll_call(self, function_call_id, *, timeout_seconds=None):
        if self.interrupt:
            raise KeyboardInterrupt("monitor interrupted")
        return {"function_call_id": function_call_id}

    def stop_app(self, app_id):
        self.stopped.append(app_id)
        return {
            "ok": True,
            "verified": True,
            "verified_termination": True,
            "app_id": app_id,
            "state": "STOPPED",
        }

    def capture_billing(self, app_id):
        return {"ok": True, "app_id": app_id, "measured_usd": 0.01}

    def volume_get(self, remote, dest):
        Path(dest).mkdir(parents=True, exist_ok=True)
        return {"returncode": 0}


def _identity(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "launch_identity.json").write_text(
        json.dumps(
            {
                "app_id": "ap-stage",
                "function_call_id": "fc-stage",
                "invocation_id": "cal-1",
                "campaign_id": "cal",
                "execution_git_sha": "b" * 40,
            }
        )
    )


def test_interrupted_recovery_keeps_termination_and_billing(tmp_path):
    from routerinterp.representations.ipr03_r5.stage_recovery import (
        interrupted_recoveries,
        recover_stage,
    )

    _identity(tmp_path)
    partial = tmp_path / "recovery" / "earlier"
    partial.mkdir(parents=True)
    (partial / "recovery_identity.json").write_text("{}")
    backend = _Backend(interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        recover_stage(
            tmp_path,
            backend=backend,
            remote_volume_path="ipr03_r5_1/cpu_production_statistics_calibration/cal",
            invocation_id="cal-1",
            campaign_id="cal",
        )
    assert backend.spawned == 0
    assert backend.stopped == ["ap-stage"]
    completed = [
        path
        for path in (tmp_path / "recovery").iterdir()
        if (path / "recovery.json").is_file()
    ]
    assert len(completed) == 1
    record = json.loads((completed[0] / "recovery.json").read_text())
    assert record["status"] == "interrupted"
    assert record["identity"]["app_id"] == "ap-stage"
    assert record["identity"]["function_call_id"] == "fc-stage"
    assert record["termination"]["state"] == "STOPPED"
    assert record["billing"]["measured_usd"] == 0.01
    assert record["earlier_interrupted_recoveries"] == ["earlier"]
    assert interrupted_recoveries(tmp_path) == ["earlier"]


def test_recovery_refuses_identity_mismatch(tmp_path):
    from routerinterp.representations.ipr03_r5.stage_recovery import recover_stage

    _identity(tmp_path)
    backend = _Backend()
    with pytest.raises(PreflightError, match="invocation_id"):
        recover_stage(
            tmp_path,
            backend=backend,
            remote_volume_path="x",
            invocation_id="other",
            campaign_id="cal",
        )
    assert backend.spawned == 0
    assert backend.stopped == []


def test_stage_settlement_recomputes_committed_expenditure(tmp_path):
    from routerinterp.representations.ipr03_r5.campaign import (
        reserve_invocation,
        settle_invocation,
    )

    stage = "cpu_production_statistics_calibration"
    reserve_invocation(
        stage,
        campaign_id="cal",
        invocation_id="cal-1",
        reservation_usd=0.316512,
        ledger_dir=tmp_path,
    )
    before = json.loads((tmp_path / f"{stage}.json").read_text())
    assert before["committed_usd"] == "0.316512"
    result = settle_invocation(
        stage,
        campaign_id="cal",
        invocation_id="cal-1",
        settled_usd=0.02,
        ledger_dir=tmp_path,
    )
    after = json.loads((tmp_path / f"{stage}.json").read_text())
    assert result["committed_usd"] == "0.02"
    assert after["committed_usd"] == "0.02"
    assert after["campaigns"]["cal"]["invocations"]["cal-1"]["status"] == "settled"


@pytest.mark.skipif(
    not TRACE_COPY.is_dir(),
    reason="downloaded routing traces are unavailable in this environment",
)
def test_routing_preflight_rejects_changed_trace(tmp_path):
    from routerinterp.representations.ipr03_r5.routing_preflight import (
        routing_integrity_preflight,
    )

    copied = tmp_path / "traces"
    shutil.copytree(TRACE_COPY, copied)
    target = next(copied.glob("*.routing.json"))
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(PreflightError, match="routing integrity preflight failed"):
        routing_integrity_preflight(copied, root=ROOT, output_dir=tmp_path / "out")
    record = json.loads((tmp_path / "out/routing_integrity_preflight.json").read_text())
    assert record["ok"] is False


def test_gpu_preflight_runs_before_model_loading():
    source = (
        ROOT / "src/routerinterp/representations/ipr03_r2/gpu_worker.py"
    ).read_text()
    assert source.index("routing_integrity_preflight(") < source.index(
        "model = _load_engineering_model("
    )


def test_calibration_remains_unauthorized_and_within_invocation_limit():
    from routerinterp.representations.ipr03_r5.calibration import (
        CALIBRATION_COMPONENTS,
        PRODUCTION_STATISTICS_CALIBRATION_AUTHORIZED,
        calibration_permitted,
    )
    from routerinterp.representations.ipr03_r5.campaign import (
        invocation_reservation,
        stage_limits,
        timeout_cost_usd,
    )

    assert PRODUCTION_STATISTICS_CALIBRATION_AUTHORIZED is False
    assert calibration_permitted() is False
    limits = stage_limits()["cpu_production_statistics_calibration"]
    assert limits["timeout_seconds"] == 1800
    assert limits["ceiling_usd"] == 0.5
    assert limits["cpu_cores"] == 8
    assert limits["memory_gib"] == 32
    assert timeout_cost_usd("cpu_production_statistics_calibration") == pytest.approx(
        0.316512
    )
    with pytest.raises(PreflightError, match="exceeds"):
        invocation_reservation("cpu_production_statistics_calibration", 0.50)
    assert invocation_reservation(
        "cpu_production_statistics_calibration", 0.316512
    ) == pytest.approx(0.316512)
    assert [row["component_id"] for row in CALIBRATION_COMPONENTS] == [
        "bootstrap_32_perm_0",
        "bootstrap_128_perm_0",
        "bootstrap_32_perm_2",
        "bootstrap_32_perm_8",
    ]
    assert os.environ.get("ROUTERINTERP_IPR03_R5_1_CALIBRATION_EXECUTE") != "1"


def _production_payload(output_dir: Path, **extra):
    from routerinterp.representations.ipr03_r2.cpu_worker import (
        _packaged_production_inputs,
    )

    return {
        **_packaged_production_inputs(),
        "output_dir": str(output_dir),
        "selected_iteration": 0,
        "fn2_lock_path": str(
            ROOT / "execution_records/ipr_03_r4_1/methodology_lock.json"
        ),
        "campaign_id": "IPR-03-R5_3-production",
        "invocation_id": "IPR-03-R5_3-production-1",
        "execution_git_sha": "c68a4e1336c197ad16d7f7f503eb0b7a57b86897",
        **extra,
    }


def _authorize_first_chunk(monkeypatch):
    from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV
    from routerinterp.representations.ipr03_r5 import production_authorization as auth

    monkeypatch.setattr(auth, "FIRST_PRODUCTION_CHUNK_AUTHORIZED", True)
    monkeypatch.setattr(
        auth, "FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED", True
    )
    monkeypatch.setenv(PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_INVOCATION_ENV, auth.AUTHORIZED_INVOCATION_ID)


def _fake_unit(calls):
    def execute(item):
        calls.append(
            {
                "unit_id": f"{item['contrast']}__iter_{item['iteration']}",
                "n_bootstrap": item["n_bootstrap"],
                "n_permutations": item["n_permutations"],
            }
        )
        uid = f"{item['contrast']}__iter_{item['iteration']}"
        root = Path(item["checkpoint_root"])
        root.mkdir(parents=True, exist_ok=True)
        (root / f"chunk_{uid}.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "unit_id": uid,
                    "n_bootstrap": item["n_bootstrap"],
                    "n_permutations": item["n_permutations"],
                }
            )
            + "\n"
        )
        return {"ok": True, "contrasts": {}}

    return execute


def test_standalone_calibration_is_cancelled():
    sys.path.insert(0, str(ROOT))
    from modal_jobs import ipr03_r5_stages as stages

    from routerinterp.representations.ipr03_r5.calibration import run_calibration

    with pytest.raises(PreflightError, match="cancelled"):
        stages.require_stage_authorized("cpu_production_statistics_calibration")
    with pytest.raises(PreflightError, match="cancelled"):
        run_calibration({"output_dir": "/tmp/unused-calibration"})


def test_first_production_chunk_measures_runtime_and_preserves_unit(
    tmp_path, monkeypatch
):
    from routerinterp.representations.ipr03_r2 import cpu_worker, fn2_ops
    from routerinterp.representations.ipr03_r4 import pins as r4_pins
    from routerinterp.representations.ipr03_r4.spec import (
        N_BOOTSTRAP_DEFAULT,
        N_PERMUTATIONS_DEFAULT,
    )
    from routerinterp.representations.ipr03_r5 import cpu_units
    from routerinterp.representations.ipr03_r5.aggregation import load_bindings

    committed_pin = (
        ROOT / "execution_records/ipr_03_r4_1/methodology_lock_expected_sha256.txt"
    ).read_text().strip()
    monkeypatch.setattr(r4_pins, "METHODOLOGY_LOCK_EXPECTED_SHA256", committed_pin)
    monkeypatch.setattr(fn2_ops, "METHODOLOGY_LOCK_EXPECTED_SHA256", committed_pin)
    _authorize_first_chunk(monkeypatch)
    calls = []
    monkeypatch.setattr(cpu_units, "execute_cpu_unit", _fake_unit(calls))
    output = tmp_path / "production"

    with pytest.raises(PreflightError, match="authorization is limited"):
        cpu_worker.cpu_analysis_worker(
            _production_payload(output), fixture_inputs=False
        )
    assert calls == []

    result = cpu_worker.cpu_analysis_worker(
        _production_payload(output, assigned_chunk="chunk_0000"),
        fixture_inputs=False,
    )
    assert result["complete"] is False
    assert len(calls) == 1
    assert calls[0]["n_bootstrap"] == N_BOOTSTRAP_DEFAULT == 2000
    assert calls[0]["n_permutations"] >= N_PERMUTATIONS_DEFAULT
    assert calls[0]["n_permutations"] >= 200
    measurement = json.loads(
        (output / "production_runtime_measurement.json").read_text()
    )
    assert measurement["source"] == "first authorized production-analysis chunk"
    assert measurement["standalone_calibration"] == "cancelled"
    assert measurement["n_bootstrap"] == 2000
    assert measurement["n_permutations"] == calls[0]["n_permutations"]
    assert measurement["seconds_per_unit"] > 0
    assert measurement["unit_timings"][0]["unit_id"] == calls[0]["unit_id"]
    bindings = load_bindings(output / "checkpoints")
    assert calls[0]["unit_id"] in bindings["units"]
    assert calls[0]["unit_id"] in result["completed_unit_ids"]
    assert result["direction_export"] is False
    assert result["artifact_lock"] is False

    # A unit duration of 2,000 seconds allows one unit within the
    # 3,600-second chunk limit, so the next assigned chunk stays incomplete.
    measurement["seconds_per_unit"] = 2000.0
    (output / "production_runtime_measurement.json").write_text(
        json.dumps(measurement, indent=2, sort_keys=True) + "\n"
    )
    first_unit = calls[0]["unit_id"]
    checkpoint = output / "checkpoints" / f"chunk_{first_unit}.json"
    checkpoint_hash = checkpoint.read_bytes()
    execution_sha = "c68a4e1336c197ad16d7f7f503eb0b7a57b86897"
    assert json.loads(checkpoint.read_text())["execution_git_sha"] == execution_sha
    assert measurement["execution_git_sha"] == execution_sha
    assert result["execution_git_sha"] == execution_sha
    timing_path = output / "checkpoints" / f"chunk_{first_unit}.timing.json"
    timing = json.loads(timing_path.read_text())
    assert timing["unit_id"] == first_unit
    assert timing["seconds"] > 0
    assert timing["execution_git_sha"] == execution_sha
    assert timing["checkpoint_sha256"] == __import__("hashlib").sha256(
        checkpoint_hash
    ).hexdigest()

    with pytest.raises(PreflightError, match="authorization is limited"):
        cpu_worker.cpu_analysis_worker(
            _production_payload(
                output,
                assigned_chunk="chunk_0001",
                invocation_id="second",
                resume_authorized=True,
            ),
            fixture_inputs=False,
        )
    assert len(calls) == 1
    assert checkpoint.read_bytes() == checkpoint_hash

    from routerinterp.representations.ipr03_r5.runtime_measurement import (
        load_unit_timing,
        measured_chunk_plan,
    )

    (output / "production_runtime_measurement.json").unlink()
    recovered = load_unit_timing(
        output / "checkpoints",
        unit_id=first_unit,
        binding_sha256=measurement["binding_sha256"],
    )
    assert recovered["seconds"] == timing["seconds"]
    from routerinterp.representations.ipr03_r5.aggregation import frozen_unit_ids

    plan = measured_chunk_plan(
        frozen_unit_ids(),
        seconds_per_unit=2000.0,
        timeout_seconds=7200,
        limit_fraction=0.5,
    )
    assert plan["chunks"][0]["unit_ids"] == [first_unit]
    plan_units = [uid for chunk in plan["chunks"] for uid in chunk["unit_ids"]]
    assert len(plan_units) == len(set(plan_units)) == 105
    for chunk in plan["chunks"]:
        assert chunk["projected_seconds"] <= plan["chunk_limit_seconds"]


def test_production_analysis_remains_unauthorized():
    from routerinterp.representations.ipr03_r2.authorization import (
        cpu_analysis_permitted,
    )
    from routerinterp.representations.ipr03_r4 import spec

    assert cpu_analysis_permitted() is False
    assert spec.PAID_EXECUTION_AUTHORIZED is False
    assert spec.CPU_ANALYSIS_AUTHORIZED is False
