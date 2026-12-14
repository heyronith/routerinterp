"""T005-A-R2 regression tests for lifecycle, resources, FA3, and provenance."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
)
from routerinterp.execution.lifecycle import (
    assert_run_id_bound,
    constructed_spec_or_reject,
    consume_authorization,
    expected_run_id,
    require_authorization,
)
from routerinterp.models.estimate import (
    download_resource_spec,
    smoke_resource_spec,
    t005b_cost_plan,
)
from routerinterp.models.fa3 import FA3BackendError, verify_fa3_backend
from routerinterp.models.manifest import sha256_json
from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.remote_config import (
    assert_remote_configs_present,
    discover_remote_configs,
)
from routerinterp.models.smoke import execute_smoke_suite
from tests.helpers import write_t005b_approvals


def _repo() -> Path:
    return Path(__file__).resolve().parents[1]


def _synth_artifact(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for rel, content in (
        ("LICENSE", b"Apache-2.0\n"),
        ("tokenizer/tokenizer.json", b'{"tok":1}'),
        ("model.safetensors", b"0123456789abcdef"),
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        files.append(
            {
                "path": rel,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "release": "paper-part1",
        "format": "xllm-native-bf16-safetensors",
        "source": {"checkpoint_id": "checkpoint_0119210"},
        "files": files,
    }
    digest = sha256_json({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    manifest["manifest_sha256"] = digest
    (root / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return digest


def test_missing_authorization_prevents_app_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import modal_jobs.huginn_integration as huginn_job

    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "empty.toml"))
    (tmp_path / "empty.toml").write_text("approvals = []\n", encoding="utf-8")
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))

    entered: list[str] = []

    class FakeApp:
        def run(self):  # noqa: ANN201
            entered.append("app.run")
            raise AssertionError("app.run must not be entered without authorization")

    monkeypatch.setattr(
        huginn_job,
        "get_cpu_runtime",
        lambda: {
            "app": FakeApp(),
            "models_volume": SimpleNamespace(
                hydrate=lambda: entered.append("hydrate"),
                info=lambda: None,
            ),
            "download_and_verify_checkpoint_job": SimpleNamespace(
                remote=lambda **k: entered.append("remote")
            ),
        },
    )
    with pytest.raises(PreflightError):
        huginn_job.execute_download(
            Authorization(
                task_id="T005-B",
                run_id="T005-B-checkpoint-download",
                authorized_budget_usd=1.0,
            )
        )
    assert entered == []


def test_cheaper_caller_spec_cannot_authorize_expensive_function(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    smoke = smoke_resource_spec()
    cheap = replace(smoke, memory_gib=8.0, max_runtime_seconds=60.0)
    write_t005b_approvals(
        tmp_path / "auth.toml",
        operation={
            "task_id": "T005-B",
            "run_id": "T005-B-gpu-smoke",
            "max_budget_usd": 15.0,
            "gpu": "H100",
            "max_runtime_seconds": smoke.max_runtime_seconds,
            "max_cpu_cores": smoke.cpu_cores,
            "max_memory_gib": smoke.memory_gib,
            "startup_timeout_seconds": smoke.startup_timeout_seconds,
            "startup_overhead_seconds": smoke.startup_overhead_seconds,
            "scaledown_window_seconds": smoke.scaledown_window_seconds,
            "storage_gib_months": smoke.storage_gib_months,
            "network_egress_gib": smoke.network_egress_gib,
        },
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "auth.toml"))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    auth = Authorization(
        task_id="T005-B",
        run_id="T005-B-gpu-smoke",
        authorized_budget_usd=15.0,
    )
    with pytest.raises(PreflightError, match="does not match the constructed"):
        constructed_spec_or_reject("gpu_smoke", cheap)
    with pytest.raises(PreflightError, match="does not match the constructed"):
        require_authorization("gpu_smoke", auth, requested_spec=cheap)


def test_volume_creation_invokes_sdk_objects_create() -> None:
    import modal
    import modal_jobs.huginn_integration as huginn_job

    sig = inspect.signature(modal.Volume.objects.create)
    assert "name" in sig.parameters
    assert "allow_existing" in sig.parameters

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeInfo:
        name = "routerinterp-models"
        created_at = "2026-01-01"

    class FakeVolume:
        def __init__(self, name: str) -> None:
            self.name = name

        def hydrate(self) -> FakeVolume:
            calls.append(("hydrate", {"name": self.name}))
            return self

        def info(self) -> FakeInfo:
            calls.append(("info", {"name": self.name}))
            info = FakeInfo()
            info.name = self.name
            return info

    class FakeObjects:
        def create(
            self, name: str, *, allow_existing: bool = False, **kwargs: Any
        ) -> None:
            calls.append(
                ("create", {"name": name, "allow_existing": allow_existing, **kwargs})
            )

    class FakeVolumeType:
        objects = FakeObjects()

        @staticmethod
        def from_name(name: str, create_if_missing: bool = False) -> FakeVolume:
            assert create_if_missing is False
            return FakeVolume(name)

    fake_modal = SimpleNamespace(Volume=FakeVolumeType)
    result = huginn_job.create_volumes_verified(fake_modal)
    assert calls[0][0] == "create"
    assert calls[0][1]["name"] == "routerinterp-models"
    assert calls[0][1]["allow_existing"] is True
    assert any(c[0] == "hydrate" for c in calls)
    assert any(c[0] == "info" for c in calls)
    assert result["volumes"][0]["hydrated"] is True


def test_cpu_download_does_not_initialize_gpu_app() -> None:
    import modal_jobs.huginn_integration as huginn_job

    cpu_src = inspect.getsource(huginn_job.get_cpu_runtime)
    assert "build_gpu_image" not in cpu_src
    assert "get_gpu_runtime" not in cpu_src
    assert huginn_job.DOWNLOAD_APP_NAME != huginn_job.GPU_APP_NAME
    huginn_job.reset_runtimes()
    assert huginn_job._gpu_runtime is None
    assert huginn_job._cpu_runtime is None


def test_remote_configuration_discovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "remote"
    for rel in (
        "configs/model.toml",
        "configs/compute.toml",
        "configs/xllm_dependencies.toml",
        "configs/gpu_constraints.txt",
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("ROUTERINTERP_ROOT", str(root))
    report = discover_remote_configs()
    assert report["ok"] is True
    assert report["routerinterp_root"] == str(root)
    assert "configs/authorizations.toml" not in report["found"]
    assert_remote_configs_present()
    # Missing file fails closed.
    (root / "configs" / "model.toml").unlink()
    with pytest.raises(FileNotFoundError):
        assert_remote_configs_present()


def test_fa3_import_only_without_cuda_ops_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_FLASH_ATTENTION_3", "true")
    monkeypatch.delenv("ENABLE_FLASH_ATTENTION_4", raising=False)

    import sys

    class FakePkg:
        pass

    # Simulate importable package without _C extension / torch ops.
    monkeypatch.setitem(sys.modules, "flash_attn_3", FakePkg())
    with pytest.raises(FA3BackendError, match="flash_attn_3._C"):
        verify_fa3_backend(torch_module=SimpleNamespace(ops=SimpleNamespace()))


def test_authorized_run_identity_and_cost_in_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pins = load_huginn_pins()
    digest = _synth_artifact(tmp_path / "art")
    synth = replace(pins, manifest_sha256=digest)

    class FakeParam:
        requires_grad = False
        dtype = "bfloat16"
        device = "cpu"

        def requires_grad_(self, value: bool) -> None:
            self.requires_grad = value

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.ndim = len(shape)

        def __getitem__(self, _i: Any) -> FakeTensor:
            return FakeTensor((self.shape[0], self.shape[-1]))

        def __sub__(self, _o: FakeTensor) -> FakeTensor:
            return self

        def abs(self) -> FakeTensor:
            return self

        def max(self) -> FakeTensor:
            return self

        def item(self) -> float:
            return 0.0

        def all(self) -> bool:
            return True

    class FakeTorch:
        long = "long"

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def synchronize() -> None:
                return None

            @staticmethod
            def reset_peak_memory_stats() -> None:
                return None

            @staticmethod
            def max_memory_allocated() -> int:
                return 0

        @staticmethod
        def tensor(data: list[Any], device: Any = None, dtype: Any = None) -> Any:
            return SimpleNamespace(shape=(len(data), len(data[0])))

        @staticmethod
        def inference_mode() -> Any:
            class CM:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *a: object) -> None:
                    return None

            return CM()

        @staticmethod
        def isfinite(_t: Any) -> FakeTensor:
            return FakeTensor((1,))

        @staticmethod
        def allclose(*_a: Any, **_k: Any) -> bool:
            return True

    class FakeModel:
        training = False

        def __init__(self) -> None:
            self._p = FakeParam()

        def parameters(self):  # noqa: ANN204
            yield self._p

        def named_parameters(self):  # noqa: ANN204
            yield "w", self._p

        def eval(self) -> None:
            self.training = False

        def __call__(self, tokens: Any, multi_segments: bool = False) -> Any:
            return FakeTensor((1, tokens.shape[1], synth.vocab_size)), None, None

    class FakeTok:
        def encode(
            self, text: str, *, bos: bool = True, eos: bool = False
        ) -> list[int]:
            return [1, 2]

        def decode(self, tokens: list[int]) -> str:
            return "x"

    config = SimpleNamespace(
        arch=synth.arch,
        num_layers=synth.num_layers,
        huginn_prelude_layers=synth.huginn_prelude_layers,
        huginn_recurrent_layers=synth.huginn_recurrent_layers,
        huginn_coda_layers=synth.huginn_coda_layers,
        loop_times=synth.loop_times,
        model_dim=synth.model_dim,
        num_experts=synth.num_experts,
        num_activated_experts=synth.num_activated_experts,
        vocab_size=synth.vocab_size,
    )

    def loader(root: Path, *, device: str | None = None) -> tuple[Any, Any, Any]:
        return FakeModel(), FakeTok(), config

    resource = smoke_resource_spec().__dict__
    result = execute_smoke_suite(
        tmp_path / "art",
        pins=synth,
        loader=loader,
        torch_module=FakeTorch(),
        results_dir=tmp_path / "out",
        run_id="T005-B-gpu-smoke",
        git_commit_sha="b" * 40,
        estimated_cost_usd=3.4877,
        resource_spec=resource,
        require_fa3=False,
    )
    assert result.provenance["run_id"] == "T005-B-gpu-smoke"
    assert result.provenance["estimated_cost_usd"] == 3.4877
    assert result.provenance["resource_spec"] == resource
    assert result.provenance["git_commit_sha"] == "b" * 40
    assert result.run_manifest["run_id"] == "T005-B-gpu-smoke"
    assert Path(result.artifact_paths[-1]).name.endswith(".manifest.json")


def test_failed_smoke_produces_failed_execution_record(tmp_path: Path) -> None:
    pins = load_huginn_pins()
    digest = _synth_artifact(tmp_path / "art")
    synth = replace(pins, manifest_sha256=digest)

    class FakeParam:
        requires_grad = False
        dtype = "float32"  # intentional failure vs bf16
        device = "cpu"

        def requires_grad_(self, value: bool) -> None:
            self.requires_grad = value

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.ndim = len(shape)

        def __getitem__(self, _i: Any) -> FakeTensor:
            return FakeTensor((self.shape[0], self.shape[-1]))

        def __sub__(self, _o: FakeTensor) -> FakeTensor:
            return self

        def abs(self) -> FakeTensor:
            return self

        def max(self) -> FakeTensor:
            return self

        def item(self) -> float:
            return 0.0

        def all(self) -> bool:
            return True

    class FakeTorch:
        long = "long"

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def synchronize() -> None:
                return None

            @staticmethod
            def reset_peak_memory_stats() -> None:
                return None

            @staticmethod
            def max_memory_allocated() -> int:
                return 0

        @staticmethod
        def tensor(data: list[Any], device: Any = None, dtype: Any = None) -> Any:
            return SimpleNamespace(shape=(len(data), len(data[0])))

        @staticmethod
        def inference_mode() -> Any:
            class CM:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *a: object) -> None:
                    return None

            return CM()

        @staticmethod
        def isfinite(_t: Any) -> FakeTensor:
            return FakeTensor((1,))

        @staticmethod
        def allclose(*_a: Any, **_k: Any) -> bool:
            return True

    class FakeModel:
        training = False

        def __init__(self) -> None:
            self._p = FakeParam()

        def parameters(self):  # noqa: ANN204
            yield self._p

        def named_parameters(self):  # noqa: ANN204
            yield "w", self._p

        def eval(self) -> None:
            self.training = False

        def __call__(self, tokens: Any, multi_segments: bool = False) -> Any:
            return FakeTensor((1, tokens.shape[1], synth.vocab_size)), None, None

    class FakeTok:
        def encode(
            self, text: str, *, bos: bool = True, eos: bool = False
        ) -> list[int]:
            return [1]

        def decode(self, tokens: list[int]) -> str:
            return "x"

    config = SimpleNamespace(
        arch=synth.arch,
        num_layers=synth.num_layers,
        huginn_prelude_layers=synth.huginn_prelude_layers,
        huginn_recurrent_layers=synth.huginn_recurrent_layers,
        huginn_coda_layers=synth.huginn_coda_layers,
        loop_times=synth.loop_times,
        model_dim=synth.model_dim,
        num_experts=synth.num_experts,
        num_activated_experts=synth.num_activated_experts,
        vocab_size=synth.vocab_size,
    )

    def loader(root: Path, *, device: str | None = None) -> tuple[Any, Any, Any]:
        return FakeModel(), FakeTok(), config

    result = execute_smoke_suite(
        tmp_path / "art",
        pins=synth,
        loader=loader,
        torch_module=FakeTorch(),
        results_dir=tmp_path / "fail",
        run_id="T005-B-gpu-smoke-fail",
        git_commit_sha="c" * 40,
        estimated_cost_usd=1.0,
        require_fa3=False,
    )
    assert result.passed is False
    assert result.run_manifest["execution_status"] == "failed"
    assert result.artifact_hashes
    assert any("non_bf16" in e or "acceptance_suite_failed" in e for e in result.errors)


def test_run_id_binding_and_storage_not_double_counted() -> None:
    assert expected_run_id("gpu_smoke") == "T005-B-gpu-smoke"
    assert_run_id_bound(
        "gpu_smoke",
        Authorization(task_id="T005-B", run_id="T005-B-gpu-smoke"),
    )
    with pytest.raises(PreflightError, match="not bound"):
        assert_run_id_bound(
            "gpu_smoke",
            Authorization(task_id="T005-B", run_id="wrong"),
        )
    assert download_resource_spec().storage_gib_months == 0.0
    plan = t005b_cost_plan()
    assert plan["operations"]["image_build"]["bound_reliable"] is False
    assert "estimate" in plan["image_build_note"].lower()


def test_campaign_total_enforced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    smoke = smoke_resource_spec()
    rows = [
        {
            "task_id": "T005-B",
            "run_id": "T005-B-total",
            "approved_by": "research-lead",
            "max_budget_usd": 1.0,  # too small for smoke
            "max_runtime_seconds": 1.0,
            "max_cpu_cores": 1.0,
            "max_memory_gib": 1.0,
            "max_containers": 1,
            "min_containers": 0,
            "retries": 0,
            "scaledown_window_seconds": 1.0,
            "startup_timeout_seconds": 1.0,
            "startup_overhead_seconds": 1.0,
            "storage_gib_months": 0.0,
            "network_egress_gib": 0.0,
        },
        {
            "task_id": "T005-B",
            "run_id": "T005-B-gpu-smoke",
            "approved_by": "research-lead",
            "max_budget_usd": 15.0,
            "gpu": "H100",
            "max_runtime_seconds": smoke.max_runtime_seconds,
            "max_cpu_cores": smoke.cpu_cores,
            "max_memory_gib": smoke.memory_gib,
            "max_containers": smoke.max_containers,
            "min_containers": smoke.min_containers,
            "retries": smoke.retries,
            "scaledown_window_seconds": smoke.scaledown_window_seconds,
            "startup_timeout_seconds": smoke.startup_timeout_seconds,
            "startup_overhead_seconds": smoke.startup_overhead_seconds,
            "storage_gib_months": smoke.storage_gib_months,
            "network_egress_gib": smoke.network_egress_gib,
        },
    ]
    from routerinterp.execution.approvals import write_approvals

    write_approvals(tmp_path / "auth.toml", rows)
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "auth.toml"))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    with pytest.raises(PreflightError, match="cumulative T005-B"):
        consume_authorization(
            "gpu_smoke",
            Authorization(
                task_id="T005-B",
                run_id="T005-B-gpu-smoke",
                authorized_budget_usd=15.0,
            ),
        )


def test_hf_token_not_on_gpu_job() -> None:
    import modal_jobs.huginn_integration as huginn_job

    plan = huginn_job.secret_binding_plan()
    assert plan["download_only"] is True
    assert plan["gpu_job_receives_hf_token"] is False
    source = (_repo() / "modal_jobs" / "huginn_integration.py").read_text()
    gpu_section = source.split("def get_gpu_runtime")[1].split("def reset_runtimes")[0]
    assert "HF_TOKEN is intentionally omitted" in gpu_section
    assert "Secret.from_name" not in gpu_section
