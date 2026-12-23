"""IPR-03-R4.2-C benchmark recovery preparation. No paid workload is executed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from modal_jobs import ipr03_r4_cpu_benchmark as cpu_bench
from modal_jobs import ipr03_r4_gpu_benchmark as gpu_bench

import routerinterp.representations.ipr03_r2.authorization as auth
from routerinterp.execution.budget import PreflightError
from routerinterp.fidelity.numerical_policy import NumericalPolicyMismatchError
from routerinterp.instrumentation.geometry import assert_checkpoint_provenance
from routerinterp.models.pins import load_huginn_pins
from routerinterp.representations.ipr03_r4 import lifecycle
from routerinterp.representations.ipr03_r4.benchmark import (
    GPU_BENCHMARK_CEILING_USD,
    output_path,
    verify_retrieved_benchmark_artifacts,
    write_artifact_seal,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    bind_path_c_checkpoint_provenance,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/huginn_500b_metadata"
CPU_RETRIEVED = (
    ROOT
    / "execution_records/ipr_03_r4_2/lifecycle/cpu"
    / "IPR-03-R4.2-cpu-benchmark/retrieved"
)
GPU_RETRIEVED = (
    ROOT
    / "execution_records/ipr_03_r4_2/lifecycle/gpu"
    / "IPR-03-R4.2-gpu-benchmark/retrieved"
)
BILLING_FIXTURE = (
    ROOT / "execution_records/ipr_03_r4_2_b/billing_report_today_hourly.json"
)


def _artifact(tmp_path: Path, *, provenance: bool = True) -> Path:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    shutil.copy2(
        FIXTURE / "artifact_manifest.json", artifact / "artifact_manifest.json"
    )
    if provenance:
        shutil.copy2(FIXTURE / "PROVENANCE.json", artifact / "PROVENANCE.json")
    return artifact


def _verified_manifest(monkeypatch):
    manifest = json.loads((FIXTURE / "artifact_manifest.json").read_text())
    monkeypatch.setattr(
        "routerinterp.models.checkpoint.verify_local_checkpoint",
        lambda artifact_dir, pins=None: manifest,
    )
    return manifest


def test_production_loader_binds_t008_checkpoint_provenance(tmp_path, monkeypatch):
    manifest = _verified_manifest(monkeypatch)
    artifact = _artifact(tmp_path)
    pins = load_huginn_pins()
    loaded = {"manifest_sha256": manifest["manifest_sha256"], "single_allocation": True}
    with pytest.raises(
        NumericalPolicyMismatchError, match="checkpoint_id must be a non-empty string"
    ):
        assert_checkpoint_provenance(
            loaded,
            expected_manifest_sha256=pins.manifest_sha256,
            expected_checkpoint_id=pins.checkpoint_id,
            expected_hub_revision=pins.hub_revision,
        )

    bound = bind_path_c_checkpoint_provenance(artifact, loaded)
    assert bound["checkpoint_id"] == manifest["source"]["checkpoint_id"]
    assert bound["checkpoint_id"] == pins.checkpoint_id
    assert bound["manifest_sha256"] == manifest["manifest_sha256"]
    provenance = json.loads((FIXTURE / "PROVENANCE.json").read_text())
    assert bound["hub_revision"] == provenance["hub_revision"] == pins.hub_revision
    assert bound["single_allocation"] is True
    assert (
        bound["provenance_binding"]["hub_revision_source"] == "artifact_PROVENANCE.json"
    )
    checked = assert_checkpoint_provenance(
        bound,
        expected_manifest_sha256=pins.manifest_sha256,
        expected_checkpoint_id=pins.checkpoint_id,
        expected_hub_revision=pins.hub_revision,
    )
    assert checked["ok"] is True
    assert checked["checkpoint_id"] == "checkpoint_0119210"
    assert checked["hub_revision"] == pins.hub_revision


def test_provenance_binding_uses_pinned_revision_without_provenance_file(
    tmp_path, monkeypatch
):
    manifest = _verified_manifest(monkeypatch)
    bound = bind_path_c_checkpoint_provenance(
        _artifact(tmp_path, provenance=False),
        {"manifest_sha256": manifest["manifest_sha256"]},
    )
    pins = load_huginn_pins()
    assert bound["hub_revision"] == pins.hub_revision
    assert bound["checkpoint_id"] == pins.checkpoint_id
    assert (
        bound["provenance_binding"]["hub_revision_source"]
        == "t008_pinned_revision_after_manifest_verification"
    )


@pytest.mark.parametrize(
    "loaded",
    [
        {},
        {"manifest_sha256": "0" * 64},
        {"manifest_sha256": None},
    ],
)
def test_provenance_binding_rejects_unverified_manifest(tmp_path, monkeypatch, loaded):
    _verified_manifest(monkeypatch)
    if loaded.get("manifest_sha256") == "0" * 64:
        with pytest.raises(PreflightError, match="manifest_sha256"):
            bind_path_c_checkpoint_provenance(_artifact(tmp_path), loaded)
    else:
        bound = bind_path_c_checkpoint_provenance(_artifact(tmp_path), loaded)
        assert bound["manifest_sha256"] == load_huginn_pins().manifest_sha256


def test_provenance_binding_rejects_mismatched_identity(tmp_path, monkeypatch):
    manifest = _verified_manifest(monkeypatch)
    artifact = _artifact(tmp_path)
    with pytest.raises(PreflightError, match="checkpoint_id"):
        bind_path_c_checkpoint_provenance(
            artifact,
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "checkpoint_id": "checkpoint_0000000",
            },
        )
    with pytest.raises(PreflightError, match="hub_revision"):
        bind_path_c_checkpoint_provenance(
            artifact,
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "hub_revision": "0" * 40,
            },
        )
    provenance = json.loads((artifact / "PROVENANCE.json").read_text())
    provenance["hub_revision"] = "1" * 40
    (artifact / "PROVENANCE.json").write_text(json.dumps(provenance))
    with pytest.raises(PreflightError, match="hub_revision"):
        bind_path_c_checkpoint_provenance(
            artifact, {"manifest_sha256": manifest["manifest_sha256"]}
        )


def test_loader_calls_provenance_binding():
    import inspect

    from routerinterp.representations.ipr03_r4 import engineering_model

    source = inspect.getsource(engineering_model.load_verified_path_c_engineering_model)
    assert "bind_path_c_checkpoint_provenance" in source
    assert "model.load_meta" in source


@pytest.mark.parametrize(
    ("kind", "retrieved", "run_id"),
    [
        ("gpu_benchmark", GPU_RETRIEVED, "IPR-03-R4.2-gpu-benchmark"),
        ("cpu_benchmark", CPU_RETRIEVED, "IPR-03-R4.2-cpu-benchmark"),
    ],
)
def test_archived_nested_download_directory_verifies(kind, retrieved, run_id):
    remote = output_path(kind.removesuffix("_benchmark"), run_id)
    result = verify_retrieved_benchmark_artifacts(
        retrieved,
        kind=kind,
        run_id=run_id,
        remote_volume_path=remote,
        execution_git_sha="1b1326f2e1415e488c6901afc13dc0ac6260e5c1",
    )
    assert result["seal_verified"] is True
    assert result["layout"] == "nested_download_directory"
    assert result["unique_resolution"] is True
    assert Path(result["resolved_directory"]).name == Path(remote).name
    assert result["run_identity"]["run_id"] == run_id


def _write_output(directory: Path, payload: dict, filename: str = "benchmark.json"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(json.dumps(payload) + "\n")
    write_artifact_seal(directory)


def test_retrieval_requires_unique_expected_directory(tmp_path):
    run_id = "retry-run"
    remote = output_path("gpu", run_id)
    name = Path(remote).name
    payload = {"ok": True, "run_id": run_id, "output_path": remote}
    _write_output(tmp_path / name, payload)
    _write_output(tmp_path, payload)
    with pytest.raises(PreflightError, match="more than one worker seal"):
        verify_retrieved_benchmark_artifacts(
            tmp_path, kind="gpu_benchmark", run_id=run_id, remote_volume_path=remote
        )


def test_retrieval_rejects_unexpected_nested_directory(tmp_path):
    run_id = "retry-run"
    remote = output_path("gpu", run_id)
    _write_output(
        tmp_path / "some-other-directory",
        {"ok": True, "run_id": run_id, "output_path": remote},
    )
    with pytest.raises(PreflightError, match="outside the expected"):
        verify_retrieved_benchmark_artifacts(
            tmp_path, kind="gpu_benchmark", run_id=run_id, remote_volume_path=remote
        )


def test_retrieval_rejects_wrong_run_identity(tmp_path):
    run_id = "retry-run"
    remote = output_path("gpu", run_id)
    _write_output(
        tmp_path / Path(remote).name,
        {"ok": True, "run_id": "IPR-03-R4.2-gpu-benchmark", "output_path": remote},
    )
    with pytest.raises(PreflightError, match="run_id"):
        verify_retrieved_benchmark_artifacts(
            tmp_path, kind="gpu_benchmark", run_id=run_id, remote_volume_path=remote
        )
    shutil.rmtree(tmp_path / Path(remote).name)
    _write_output(
        tmp_path / Path(remote).name,
        {
            "ok": True,
            "run_id": run_id,
            "output_path": output_path("gpu", "IPR-03-R4.2-gpu-benchmark"),
        },
    )
    with pytest.raises(PreflightError, match="output_path"):
        verify_retrieved_benchmark_artifacts(
            tmp_path, kind="gpu_benchmark", run_id=run_id, remote_volume_path=remote
        )


def test_retrieval_rejects_corrupted_nested_seal():
    import tempfile

    run_id = "IPR-03-R4.2-cpu-benchmark"
    remote = output_path("cpu", run_id)
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "retrieved"
        shutil.copytree(CPU_RETRIEVED, target)
        nested = target / Path(remote).name
        (nested / "benchmark.json").write_text('{"ok": false}\n')
        with pytest.raises(PreflightError, match="worker seal"):
            verify_retrieved_benchmark_artifacts(
                target,
                kind="cpu_benchmark",
                run_id=run_id,
                remote_volume_path=remote,
            )


def test_archived_hourly_billing_fixture_reconciles_measured_expenditure():
    rows = json.loads(BILLING_FIXTURE.read_text())
    report = {
        "ok": True,
        "rows": rows,
        "query": (
            "modal billing report --for today --resolution h --show-resources --json"
        ),
    }
    cpu = lifecycle.measure_benchmark_billing(
        "ap-StfgQIFTrtdyrzpnIhmcpm", report=report
    )
    gpu = lifecycle.measure_benchmark_billing(
        "ap-j3ngdiNX1tuhxjvfs7VYLI", report=report
    )
    assert cpu["measured_usd_decimal"] == "0.15853728"
    assert gpu["measured_usd_decimal"] == "0.02933507"
    assert cpu["n_resource_rows"] == 3
    assert gpu["n_resource_rows"] == 3
    assert cpu["measured_usd"] <= 1.0
    assert gpu["measured_usd"] <= GPU_BENCHMARK_CEILING_USD

    duplicated = {**report, "rows": rows + rows}
    cpu_dup = lifecycle.measure_benchmark_billing(
        "ap-StfgQIFTrtdyrzpnIhmcpm", report=duplicated
    )
    gpu_dup = lifecycle.measure_benchmark_billing(
        "ap-j3ngdiNX1tuhxjvfs7VYLI", report=duplicated
    )
    assert cpu_dup["measured_usd_decimal"] == "0.15853728"
    assert gpu_dup["measured_usd_decimal"] == "0.02933507"
    assert cpu_dup["n_resource_rows"] == 3


def test_conflicting_duplicate_billing_rows_are_rejected():
    rows = json.loads(BILLING_FIXTURE.read_text())
    conflict = dict(rows[0])
    conflict["cost"] = "9.0"
    with pytest.raises(PreflightError, match="disagree on cost"):
        lifecycle.measure_benchmark_billing(
            "ap-StfgQIFTrtdyrzpnIhmcpm",
            report={"ok": True, "rows": rows + [conflict]},
        )


def test_missing_billing_rows_are_refused():
    with pytest.raises(PreflightError, match="no Modal billing rows"):
        lifecycle.measure_benchmark_billing(
            "ap-missing", report={"ok": True, "rows": []}
        )


def test_live_billing_query_matches_archived_command(monkeypatch):
    captured = {}

    class Result:
        returncode = 0
        stdout = BILLING_FIXTURE.read_text()
        stderr = ""

    def run(cmd, capture_output, text):
        captured["cmd"] = cmd
        return Result()

    monkeypatch.setattr("subprocess.run", run)
    fetched = lifecycle.fetch_today_hourly_billing()
    assert fetched["ok"] is True
    assert captured["cmd"][1:] == [
        "billing",
        "report",
        "--for",
        "today",
        "--resolution",
        "h",
        "--show-resources",
        "--json",
    ]
    measured = lifecycle.measure_benchmark_billing(
        "ap-j3ngdiNX1tuhxjvfs7VYLI", report=fetched
    )
    assert measured["measured_usd_decimal"] == "0.02933507"


def test_production_backend_uses_hourly_benchmark_billing(monkeypatch):
    rows = json.loads(BILLING_FIXTURE.read_text())
    monkeypatch.setattr(
        lifecycle,
        "fetch_today_hourly_billing",
        lambda: {"ok": True, "rows": rows},
    )
    backend = lifecycle.ProductionModalBackend()
    result = backend.capture_billing("ap-StfgQIFTrtdyrzpnIhmcpm")
    assert result["measured_usd_decimal"] == "0.15853728"


@pytest.mark.parametrize("module", [cpu_bench, gpu_bench])
def test_benchmark_function_kwargs_omit_deprecated_max_inputs(module):
    spec = (
        cpu_bench.CPU_BENCHMARK_SPEC
        if module is cpu_bench
        else gpu_bench.GPU_BENCHMARK_SPEC
    )
    kwargs = module.benchmark_function_kwargs(spec)
    assert "max_inputs" not in kwargs
    assert kwargs["single_use_containers"] is True
    assert kwargs["max_containers"] == 1
    assert kwargs["retries"] == 0
    assert kwargs["timeout"] == 1800


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_launch_closes_detached_context_after_lifecycle(kind, tmp_path, monkeypatch):
    import routerinterp.execution.approvals as approvals

    monkeypatch.setattr(approvals, "ledger_path", lambda: tmp_path / "ledger.json")
    monkeypatch.setattr(auth, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "HARDWARE_BENCHMARK_AUTHORIZED", True)
    monkeypatch.setenv(auth.PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.BENCHMARK_EXECUTE_ENV, "1")

    module = cpu_bench if kind == "cpu" else gpu_bench
    context_module = (
        "modal_jobs.ipr03_r4_cpu_analysis"
        if kind == "cpu"
        else "modal_jobs.ipr03_r4_gpu_engineering"
    )
    closed = []
    monkeypatch.setattr(
        f"{context_module}.close_detached_app_context",
        lambda: closed.append(True),
    )
    run_id = f"close-{kind}"
    remote = output_path(kind, run_id)
    volume = tmp_path / "volume"
    nested_source = volume
    _write_output(
        nested_source,
        {"ok": True, "run_id": run_id, "output_path": remote},
    )
    backend = lifecycle.MockExternalBackend(
        call_results={"fc-mock-ipr03-r4": {"ok": True}},
        volume_trees={remote: volume},
    )
    launch = (
        module.launch_detached_cpu_benchmark
        if kind == "cpu"
        else module.launch_detached_gpu_benchmark
    )
    out = launch({"run_id": run_id}, backend=backend, output_dir=tmp_path / "life")
    assert out["lifecycle_complete"] is True
    assert closed == [True]

    closed.clear()
    failing = lifecycle.MockExternalBackend(
        poll_error=RuntimeError("worker failed"),
        volume_trees={remote: volume},
    )
    with pytest.raises(PreflightError, match="worker failed"):
        launch(
            {"run_id": run_id + "-failed"},
            backend=failing,
            output_dir=tmp_path / "failed",
        )
    assert closed == [True]


def test_benchmark_authorization_does_not_authorize_production(monkeypatch):
    from routerinterp.representations.ipr03_r4 import spec

    monkeypatch.setenv(auth.PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.BENCHMARK_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CPU_ANALYSIS_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.GPU_ENGINEERING_EXECUTE_ENV, "1")
    assert spec.CPU_ANALYSIS_AUTHORIZED is False
    assert spec.GPU_ENGINEERING_AUTHORIZED is False
    assert auth.cpu_analysis_permitted() is False
    assert auth.gpu_engineering_permitted() is False
    assert spec.PAID_EXECUTION_AUTHORIZED == spec.HARDWARE_BENCHMARK_AUTHORIZED
    monkeypatch.delenv(auth.PAID_EXECUTE_ENV, raising=False)
    monkeypatch.delenv(auth.BENCHMARK_EXECUTE_ENV, raising=False)
    assert auth.benchmark_permitted() is False
    with pytest.raises(PreflightError, match="not authorized"):
        gpu_bench.launch_detached_gpu_benchmark(
            {"run_id": "IPR-03-R4.2-C-gpu-benchmark-retry"}
        )


def test_gpu_retry_uses_new_run_identity_and_preserves_failed_output():
    retry = "IPR-03-R4.2-C-gpu-benchmark-retry"
    original = "IPR-03-R4.2-gpu-benchmark"
    assert output_path("gpu", retry) != output_path("gpu", original)
    command = gpu_bench.launch_command()
    assert retry in command
    assert f'"{original}"' not in command
    assert gpu_bench.GPU_BENCHMARK_SPEC.max_runtime_seconds == 1800
    assert gpu_bench.GPU_BENCHMARK_SPEC.max_containers == 1
    assert gpu_bench.GPU_BENCHMARK_SPEC.retries == 0
    assert GPU_BENCHMARK_CEILING_USD == 1.75
