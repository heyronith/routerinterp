"""IPR-03-R4.2 bounded benchmark readiness. No paid workload is executed."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from modal_jobs import ipr03_r4_cpu_benchmark as cpu_bench
from modal_jobs import ipr03_r4_gpu_benchmark as gpu_bench

import routerinterp.representations.ipr03_r2.authorization as auth
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.benchmark import (
    BENCHMARK_ENVELOPE_USD,
    CPU_BENCHMARK_CEILING_USD,
    GPU_BENCHMARK_CEILING_USD,
    GPU_SEQUENCE_LENGTHS,
    benchmark_gpu_workload,
    output_path,
    verify_artifact_seal,
    verify_runtime_inventory,
    write_artifact_seal,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    PathCEngineeringAdapter,
)
from routerinterp.representations.ipr03_r4.lifecycle import ProductionModalBackend
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn

ROOT = Path(__file__).resolve().parents[1]


class FakeImage:
    def __init__(self, record, label):
        self.record = record
        record["image"] = label

    def pip_install(self, *args, **kwargs):
        self.record.setdefault("pip", []).extend(args)
        return self

    def env(self, values):
        self.record.setdefault("image_env", {}).update(values)
        return self

    def add_local_dir(self, local, remote_path):
        self.record.setdefault("mounted", []).append((str(local), remote_path))
        return self

    def add_local_file(self, local, remote_path):
        self.record.setdefault("mounted", []).append((str(local), remote_path))
        return self

    def add_local_python_source(self, module, copy=True):
        self.record.setdefault("mounted", []).append((module, "python_source"))
        return self


class FakeFunction:
    def __init__(self, record, fn):
        self.record = record
        self.fn = fn

    def spawn(self, payload):
        self.record["spawned_payload"] = payload
        self.record["spawned_function"] = self.fn.__name__
        return SimpleNamespace(object_id="fc-default-production")


class FakeApp:
    def __init__(self, record, name):
        self.record = record
        self.app_id = "ap-DefaultProduction01"
        record["app_name"] = name

    def function(self, **kwargs):
        self.record["function_kwargs"] = kwargs

        def decorate(fn):
            return FakeFunction(self.record, fn)

        return decorate

    def run(self, detach=False):
        self.record["detached"] = detach
        app = self

        class Context:
            def __enter__(self):
                return app

            def __exit__(self, *args):
                return None

        return Context()


class FakeVolume:
    record: dict = {}

    def hydrate(self):
        self.record["volume_hydrated"] = True

    @classmethod
    def from_name(cls, name, create_if_missing=False):
        return cls()


def _fake_modal(record):
    image_api = SimpleNamespace(
        debian_slim=lambda python_version: FakeImage(
            record, f"debian_slim:{python_version}"
        ),
        from_id=lambda image_id: FakeImage(record, image_id),
    )
    return SimpleNamespace(
        Image=image_api,
        App=lambda name: FakeApp(record, name),
        Volume=FakeVolume,
    )


def _authorize(monkeypatch, tmp_path):
    import routerinterp.execution.approvals as approvals

    monkeypatch.setattr(approvals, "ledger_path", lambda: tmp_path / "ledger.json")
    monkeypatch.setattr(auth, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "HARDWARE_BENCHMARK_AUTHORIZED", True)
    monkeypatch.setenv(auth.PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.BENCHMARK_EXECUTE_ENV, "1")


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_default_production_launch_uses_registered_modal_worker(
    kind, tmp_path, monkeypatch
):
    _authorize(monkeypatch, tmp_path)
    record = {}
    module = cpu_bench if kind == "cpu" else gpu_bench
    monkeypatch.setattr(module, "modal", _fake_modal(record))
    monkeypatch.setattr(FakeVolume, "record", record)

    run_id = f"r42-{kind}-default"
    remote = output_path(kind, run_id)
    volume = tmp_path / "volume"
    volume.mkdir()
    (volume / "benchmark.json").write_text(
        json.dumps({"ok": True, "run_id": run_id, "output_path": remote}) + "\n"
    )
    (volume / "runtime_inventory.json").write_text('{"ok": true}\n')
    write_artifact_seal(volume)

    stopped = []
    monkeypatch.setattr(
        ProductionModalBackend,
        "poll_call",
        lambda self, function_call_id, timeout_seconds=None: {
            "ok": True,
            "status": "completed",
        },
    )

    def stop(self, app_id):
        stopped.append(app_id)
        return {"ok": True, "verified": True, "app_id": app_id}

    monkeypatch.setattr(ProductionModalBackend, "stop_app", stop)
    monkeypatch.setattr(
        ProductionModalBackend,
        "capture_billing",
        lambda self, app_id: {
            "ok": True,
            "app_id": app_id,
            "measured_usd": 0.0,
            "source": "modal_billing_unique_object_id",
        },
    )

    def volume_get(self, remote_path, dest):
        assert remote_path == remote
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for path in volume.iterdir():
            (dest / path.name).write_bytes(path.read_bytes())
        return {"returncode": 0, "remote": remote_path}

    monkeypatch.setattr(ProductionModalBackend, "volume_get", volume_get)

    backend = module.production_backend()
    assert isinstance(backend, ProductionModalBackend)
    assert backend.spawn_fn is module._spawn_registered

    launch = (
        module.launch_detached_cpu_benchmark
        if kind == "cpu"
        else module.launch_detached_gpu_benchmark
    )
    out = launch({"run_id": run_id}, output_dir=tmp_path / "lifecycle")

    assert record["spawned_function"] == f"run_{kind}_benchmark_remote"
    assert record["spawned_payload"]["output_path"] == remote
    assert record["detached"] is True
    assert record["volume_hydrated"] is True
    kwargs = record["function_kwargs"]
    assert kwargs["timeout"] == 1800
    assert kwargs["max_containers"] == 1
    assert kwargs["retries"] == 0
    assert kwargs["single_use_containers"] is True
    assert kwargs["env"][auth.BENCHMARK_EXECUTE_ENV] == "1"
    assert kwargs["env"][auth.PAID_EXECUTE_ENV] == "1"
    mounted = {remote_path for _, remote_path in record["mounted"]}
    assert "/root/configs" in mounted
    assert "/root/execution_records/t010_b_r1/artifacts/extraction/primary" in mounted
    assert "/root/execution_records/ipr_03_r4_2/inputs/discovery_texts.json" in mounted
    assert (
        "/root/execution_records/ipr_03_r4_2/inputs/committed_evidence_manifest.json"
        in mounted
    )
    if kind == "gpu":
        assert "/root/src" in mounted
    if kind == "gpu":
        assert kwargs["gpu"] == "L40S"
        assert record["image"] == gpu_bench.PINNED_PATH_C_IMAGE_ID
    else:
        assert "scikit-learn==1.6.1" in record["pip"]
        assert "/root/src" in mounted
    assert out["lifecycle_complete"] is True
    assert out["artifact_integrity"]["worker_seal"]["seal_verified"] is True
    assert stopped == ["ap-DefaultProduction01"]
    reservation = json.loads((tmp_path / "lifecycle/reservation.json").read_text())
    expected = CPU_BENCHMARK_CEILING_USD if kind == "cpu" else GPU_BENCHMARK_CEILING_USD
    assert reservation["reserved_usd"] == expected
    assert reservation["run_id"] == run_id
    assert (tmp_path / "lifecycle/billing_reconciliation.json").is_file()
    assert (tmp_path / "lifecycle/expenditure_monitor.json").is_file()


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_remote_runtime_inventory_contains_sources_and_inputs(kind):
    inventory = verify_runtime_inventory(kind)
    assert inventory["ok"] is True
    assert inventory["git_checkout_required"] is False
    assert inventory["discovery_evidence"]["n_records"] == 840
    assert (
        "execution_records/ipr_03_r4_2/inputs/discovery_texts.json"
        in inventory["files"]
    )
    assert inventory["authentication"]["git_checkout_used"] is False
    assert inventory["authentication"]["evidence_files_verified"] == 840
    module = cpu_bench if kind == "cpu" else gpu_bench
    declared = {item["local"] for item in module.image_contents()}
    assert "execution_records/t010_b_r1/artifacts/extraction/primary" in declared
    assert "execution_records/ipr_03_r4_2/inputs/discovery_texts.json" in declared
    assert (
        "execution_records/ipr_03_r4_2/inputs/committed_evidence_manifest.json"
        in declared
    )
    assert "configs" in declared


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_remote_image_layout_authenticates_inputs_without_git(
    kind, tmp_path, monkeypatch
):
    import shutil

    from routerinterp.representations.ipr03_r4.benchmark import (
        load_authenticated_discovery,
    )

    module = cpu_bench if kind == "cpu" else gpu_bench
    remote = tmp_path / "root"
    remote.mkdir()
    for item in module.image_contents():
        source = ROOT / item["local"]
        if item["kind"] == "python":
            destination = remote / "routerinterp"
        else:
            destination = Path(item["remote"].replace("/root", str(remote), 1))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)
    assert not (remote / ".git").exists()
    monkeypatch.setenv("ROUTERINTERP_ROOT", str(remote))
    monkeypatch.setenv("PATH", "")

    inventory = verify_runtime_inventory(kind)
    assert inventory["ok"] is True
    assert Path(inventory["root"]) == remote
    data = load_authenticated_discovery()
    assert data["n_records"] == 840
    assert data["features_by_iter"][0].shape == (840, 1536)
    lengths = sorted(len(tokens) for tokens in data["token_batches"])
    assert (lengths[0], lengths[len(lengths) // 2], lengths[-1]) == (127, 173, 202)

    evidence = next(
        (remote / "execution_records/t010_b_r1/artifacts/extraction/primary").glob(
            "ep-discovery-*.json"
        )
    )
    evidence.write_text(evidence.read_text() + "\n")
    with pytest.raises(PreflightError, match="missing required contents"):
        verify_runtime_inventory(kind)
    with pytest.raises(PreflightError, match="hash mismatch"):
        load_authenticated_discovery()


def test_unique_output_paths_differ_by_run():
    assert output_path("cpu", "run-a") != output_path("cpu", "run-b")
    assert output_path("cpu", "run-a") != output_path("gpu", "run-a")
    assert output_path("cpu", "run/a") != output_path("cpu", "run_a")
    with pytest.raises(PreflightError):
        output_path("cpu", "")


def test_corrupted_worker_seal_is_rejected(tmp_path):
    (tmp_path / "benchmark.json").write_text('{"ok": true}\n')
    write_artifact_seal(tmp_path)
    assert verify_artifact_seal(tmp_path)["seal_verified"] is True
    (tmp_path / "benchmark.json").write_text('{"ok": false}\n')
    with pytest.raises(PreflightError, match="worker seal"):
        verify_artifact_seal(tmp_path)


def test_gpu_benchmark_uses_representative_sequence_lengths():
    pytest.importorskip("torch")
    model = build_tiny_huginn(cfg=tiny_fixture_config(loop_times=4))
    adapter = PathCEngineeringAdapter(
        model=model,
        load_meta={"fixture": "miniature_huginn"},
        allow_cpu_fixture=True,
    )
    tokens = [[1 + (i % 100) for i in range(202)]]
    out = benchmark_gpu_workload(
        adapter,
        token_batches=tokens,
        sequence_lengths=GPU_SEQUENCE_LENGTHS,
        n_packs_per_length=1,
    )
    assert [row["sequence_length"] for row in out["sequence_lengths"]] == [
        127,
        173,
        202,
    ]
    assert all(row["n_condition_forwards"] == 4 for row in out["sequence_lengths"])
    assert all(
        row["measured_seconds_per_forward"] > 0 for row in out["sequence_lengths"]
    )


def test_benchmark_budget_stays_within_envelope():
    assert (
        CPU_BENCHMARK_CEILING_USD + GPU_BENCHMARK_CEILING_USD <= BENCHMARK_ENVELOPE_USD
    )
    assert cpu_bench.registration_spec()["reservation_usd"] == CPU_BENCHMARK_CEILING_USD
    assert gpu_bench.registration_spec()["reservation_usd"] == GPU_BENCHMARK_CEILING_USD


def test_unauthorized_default_launch_refuses_before_modal(monkeypatch):
    monkeypatch.delenv(auth.PAID_EXECUTE_ENV, raising=False)
    monkeypatch.delenv(auth.BENCHMARK_EXECUTE_ENV, raising=False)
    with pytest.raises(PreflightError, match="not authorized"):
        cpu_bench.launch_detached_cpu_benchmark({"run_id": "unauthorized"})
    with pytest.raises(PreflightError, match="not authorized"):
        gpu_bench.launch_detached_gpu_benchmark({"run_id": "unauthorized"})


def test_benchmark_authorization_does_not_authorize_production_analysis(monkeypatch):
    from routerinterp.representations.ipr03_r4 import spec

    monkeypatch.setenv(auth.PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CPU_ANALYSIS_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.GPU_ENGINEERING_EXECUTE_ENV, "1")
    assert spec.CPU_ANALYSIS_AUTHORIZED is False
    assert spec.GPU_ENGINEERING_AUTHORIZED is False
    assert auth.cpu_analysis_permitted() is False
    assert auth.gpu_engineering_permitted() is False
    with pytest.raises(PreflightError, match="not authorized"):
        auth.require_cpu_authorized()
    with pytest.raises(PreflightError, match="not authorized"):
        auth.require_gpu_authorized()


def test_memory_consumption_is_recorded():
    from routerinterp.representations.ipr03_r4.benchmark import memory_consumption

    measured = memory_consumption()
    assert measured["process_peak_rss_bytes"] > 0
    assert measured["largest_child_peak_rss_bytes"] >= 0


def test_outstanding_production_blockers_are_registered_as_unresolved():
    blockers = json.loads(
        (ROOT / "execution_records/ipr_03_r4_2/outstanding_blockers.json").read_text()
    )
    ids = {item["id"]: item for item in blockers["blockers"]}
    for key in (
        "cpu_chunk_aggregation_before_artifact_lock",
        "gpu_engineering_input_authentication",
        "natural_routing_shifts_from_matched_pairs",
        "t012_routing_trace_coverage_and_integrity",
    ):
        assert ids[key]["status"] == "unresolved"
        assert ids[key]["resolved"] is False
