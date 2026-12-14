"""T005-A-R1: executable job bodies, Xet retrieval, guarded lifecycle."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    clear_remote_contact_hooks,
    register_remote_contact_hook,
)
from routerinterp.execution.lifecycle import (
    OPERATION_SPECS,
    require_authorization,
    run_authorized,
    unauthorized_blocked_summary,
)
from routerinterp.models.estimate import PROPOSED_T005B_BUDGET_USD, t005b_cost_plan
from routerinterp.models.huginn import HuginnModelAdapter
from routerinterp.models.manifest import ManifestError, sha256_json
from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.retrieval import (
    PINNED_HUGGINGFACE_HUB,
    allow_patterns_from_manifest,
    configure_xet_environment,
    download_and_verify_checkpoint,
    hf_hub_download_kwargs,
    snapshot_download_kwargs,
)
from routerinterp.models.smoke import execute_smoke_suite
from tests.helpers import write_t005b_approvals


def _repo() -> Path:
    return Path(__file__).resolve().parents[1]


def _build_synthetic_artifact(
    root: Path, *, checkpoint_id: str = "checkpoint_0119210"
) -> str:
    root.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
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
        "source": {"checkpoint_id": checkpoint_id},
        "files": files,
    }
    digest = sha256_json({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    manifest["manifest_sha256"] = digest
    (root / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return digest


def test_snapshot_kwargs_are_xet_era() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    from routerinterp.models.checkpoint import build_fetch_plan

    plan = build_fetch_plan()
    kwargs = snapshot_download_kwargs(
        plan, local_dir="/models/x", allow_patterns=["artifact_manifest.json"]
    )
    assert "local_dir_use_symlinks" not in kwargs
    assert "resume_download" not in kwargs
    assert kwargs["revision"] == plan.hub_revision
    assert kwargs["force_download"] is False
    snap_params = set(inspect.signature(snapshot_download).parameters)
    assert set(kwargs) <= snap_params
    hub_kwargs = hf_hub_download_kwargs(
        plan, filename="artifact_manifest.json", local_dir="/tmp"
    )
    assert "local_dir_use_symlinks" not in hub_kwargs
    assert set(hub_kwargs) <= set(inspect.signature(hf_hub_download).parameters)
    assert PINNED_HUGGINGFACE_HUB == "2.7.0"


def test_configure_xet_clears_obsolete_hf_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "1")
    applied = configure_xet_environment(high_performance=True)
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in __import__("os").environ
    assert applied["HF_XET_HIGH_PERFORMANCE"] == "1"


def test_mocked_download_manifest_first_and_cache(tmp_path: Path) -> None:
    pins = load_huginn_pins()
    # Build a source tree that the fake Hub will "serve".
    hub_root = tmp_path / "hub"
    digest = _build_synthetic_artifact(hub_root)
    # Override pins by constructing a local verify target using the synthetic digest.
    # Use a custom pins-like path: call download with injected callables and a
    # temporary pins object via monkeypatch of verify expected digest.

    target = tmp_path / "artifact"
    calls: list[str] = []

    def fake_hf_hub_download(**kwargs: Any) -> str:
        calls.append("manifest")
        assert kwargs["filename"] == "artifact_manifest.json"
        assert kwargs["revision"] == pins.hub_revision
        assert "local_dir_use_symlinks" not in kwargs
        dest = Path(kwargs["local_dir"])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "artifact_manifest.json").write_text(
            (hub_root / "artifact_manifest.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return str(dest / "artifact_manifest.json")

    def fake_snapshot_download(**kwargs: Any) -> str:
        calls.append("snapshot")
        assert "local_dir_use_symlinks" not in kwargs
        assert kwargs["revision"] == pins.hub_revision
        patterns = set(kwargs["allow_patterns"])
        assert "artifact_manifest.json" in patterns
        assert "model.safetensors" in patterns
        dest = Path(kwargs["local_dir"])
        for path in hub_root.rglob("*"):
            if path.is_file():
                rel = path.relative_to(hub_root)
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(path.read_bytes())
        return str(dest)

    # Patch expected digest by writing pins override through verify using custom
    # HuginnPins clone with synthetic digest.
    from dataclasses import replace

    synth_pins = replace(
        pins,
        manifest_sha256=digest,
        # keep checkpoint_id
    )

    evidence = download_and_verify_checkpoint(
        target,
        pins=synth_pins,
        hf_hub_download=fake_hf_hub_download,
        snapshot_download=fake_snapshot_download,
    )
    assert evidence["status"] == "downloaded_verified"
    assert evidence["files_verified"] == 3
    assert evidence["redownloaded"] is True
    assert calls == ["manifest", "snapshot"]
    assert "token_present" in evidence
    # Never serialize raw credential material.
    assert evidence.get("token") is None
    assert evidence.get("HF_TOKEN") is None

    # Second call should reuse verified cache (no Hub calls).
    calls.clear()
    cached = download_and_verify_checkpoint(
        target,
        pins=synth_pins,
        hf_hub_download=fake_hf_hub_download,
        snapshot_download=fake_snapshot_download,
    )
    assert cached["status"] == "cached_verified"
    assert cached["redownloaded"] is False
    assert calls == []


def test_download_rejects_wrong_manifest_before_weights(tmp_path: Path) -> None:
    pins = load_huginn_pins()
    staging_src = tmp_path / "bad"
    _build_synthetic_artifact(staging_src, checkpoint_id="checkpoint_0000000")

    def fake_hf_hub_download(**kwargs: Any) -> str:
        dest = Path(kwargs["local_dir"])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "artifact_manifest.json").write_text(
            (staging_src / "artifact_manifest.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return str(dest / "artifact_manifest.json")

    def boom_snapshot(**_kwargs: Any) -> str:
        raise AssertionError("weights must not download after manifest failure")

    with pytest.raises(ManifestError):
        download_and_verify_checkpoint(
            tmp_path / "out",
            pins=pins,
            hf_hub_download=fake_hf_hub_download,
            snapshot_download=boom_snapshot,
        )


def test_allow_patterns_restricted_to_manifest() -> None:
    manifest = {
        "files": [
            {"path": "LICENSE", "size_bytes": 1, "sha256": "a" * 64},
            {"path": "model.safetensors", "size_bytes": 1, "sha256": "b" * 64},
        ]
    }
    patterns = allow_patterns_from_manifest(manifest)
    assert patterns[0] == "artifact_manifest.json"
    assert "LICENSE" in patterns
    assert "model.safetensors" in patterns


def test_adapter_no_typeerror_fallback_and_skip_guard(tmp_path: Path) -> None:
    pins = load_huginn_pins()
    adapter = HuginnModelAdapter(pins=pins)
    art = tmp_path / "a"
    art.mkdir()

    def bad_loader(root: Path) -> tuple[Any, Any, Any]:  # missing device=
        raise AssertionError("should not be called via TypeError fallback")

    with pytest.raises(TypeError):
        adapter.load(art, skip_integrity=True, loader=bad_loader)

    with pytest.raises(ValueError, match="injected test fixtures"):
        adapter.load(art, skip_integrity=True)


def test_mocked_smoke_suite_returns_measurements(tmp_path: Path) -> None:
    pins = load_huginn_pins()
    digest = _build_synthetic_artifact(tmp_path / "art")
    from dataclasses import replace

    synth = replace(pins, manifest_sha256=digest)

    class FakeParam:
        def __init__(self) -> None:
            self.requires_grad = False
            self.device = "cpu"
            self.dtype = "bfloat16"

        def requires_grad_(self, value: bool) -> None:
            self.requires_grad = value

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.ndim = len(shape)

        def __getitem__(self, _item: Any) -> FakeTensor:
            return FakeTensor((self.shape[0], self.shape[-1]))

        def __sub__(self, other: FakeTensor) -> FakeTensor:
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

                def __exit__(self, *args: object) -> None:
                    return None

            return CM()

        @staticmethod
        def isfinite(_t: Any) -> FakeTensor:
            return FakeTensor((1,))

        @staticmethod
        def allclose(a: Any, b: Any, atol: float = 0.0, rtol: float = 0.0) -> bool:
            return True

    class FakeModel:
        def __init__(self) -> None:
            self.training = False
            self._p = FakeParam()

        def parameters(self):  # noqa: ANN204
            yield self._p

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
        assert device is None or isinstance(device, str)
        return FakeModel(), FakeTok(), config

    result = execute_smoke_suite(
        tmp_path / "art",
        pins=synth,
        loader=loader,
        torch_module=FakeTorch(),
        results_dir=tmp_path / "results",
        run_id="unit-smoke",
        git_commit_sha="a" * 40,
        require_fa3=False,
    )
    assert result.checks["native_loader_initialization"] is True
    assert result.checks["finite_next_token_logits"] is True
    assert "model_loading_s" in result.timings_s
    assert result.measurements["repeated_forward_max_abs_diff"] == 0.0
    assert result.run_manifest
    assert result.artifact_hashes
    # H100 / FA3 are measured false on CPU mock — suite may not fully pass.
    assert "actual_h100_hardware" in result.checks


def test_job_bodies_are_not_placeholders() -> None:
    import modal_jobs.huginn_integration as huginn_job

    source = (_repo() / "modal_jobs" / "huginn_integration.py").read_text()
    assert "not_executed_in_t005a" not in source
    assert "run_checkpoint_download" in source
    assert "execute_smoke_suite" in source
    assert "Volume.from_name(MODELS_VOLUME" in source
    assert ".commit()" in source
    assert huginn_job.integration_plan()["placeholder_bodies"] is False
    assert huginn_job.integration_plan()["cpu_gpu_apps_isolated"] is True
    recipe = huginn_job.image_recipe()
    assert "cuda" in recipe["cuda_base"]
    assert recipe["flash_attention"]["commit"] == huginn_job.FA3_COMMIT
    gpu_fn = source.split("def build_gpu_image")[1].split("def _volume_handles")[0]
    assert "debian_slim" not in gpu_fn


def test_resource_specs_match_function_kwargs() -> None:
    import modal_jobs.huginn_integration as huginn_job

    from routerinterp.execution.budget import function_kwargs_from_spec


    huginn_job.assert_function_kwargs_match_specs()
    assert huginn_job.DOWNLOAD_KWARGS == function_kwargs_from_spec(
        huginn_job.DOWNLOAD_SPEC
    )
    assert huginn_job.SMOKE_KWARGS == function_kwargs_from_spec(huginn_job.SMOKE_SPEC)
    assert huginn_job.SMOKE_KWARGS["gpu"] == "H100"
    assert "gpu" not in huginn_job.DOWNLOAD_KWARGS


def test_unauthorized_lifecycle_blocks_all_operations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "empty.toml"))
    (tmp_path / "empty.toml").write_text("approvals = []\n", encoding="utf-8")
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    summary = unauthorized_blocked_summary()
    assert summary["would_contact_modal"] is False
    for name in OPERATION_SPECS:
        assert "UNEXPECTED_ALLOWED" not in summary["blocked"][name]

    contacts: list[str] = []
    register_remote_contact_hook(lambda: contacts.append("remote"))
    try:
        auth = Authorization(
            task_id="T005-B",
            run_id="nope",
            authorized_budget_usd=0.0,
            remaining_budget_usd=0.0,
        )

        def boom() -> None:
            raise AssertionError("must not run")

        with pytest.raises(PreflightError):
            run_authorized("gpu_smoke", auth, boom)
        with pytest.raises(PreflightError):
            require_authorization("image_build", auth)
        assert contacts == []
    finally:
        clear_remote_contact_hooks()


def test_authorized_lifecycle_consumes_before_callable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from routerinterp.models.estimate import smoke_resource_spec

    spec = smoke_resource_spec()
    approvals = tmp_path / "auth.toml"
    write_t005b_approvals(
        approvals,
        operation={
            "task_id": "T005-B",
            "run_id": "T005-B-gpu-smoke",
            "max_budget_usd": 15.0,
            "gpu": "H100",
            "max_runtime_seconds": spec.max_runtime_seconds,
            "max_cpu_cores": spec.cpu_cores,
            "max_memory_gib": spec.memory_gib,
            "startup_timeout_seconds": spec.startup_timeout_seconds,
            "startup_overhead_seconds": spec.startup_overhead_seconds,
            "scaledown_window_seconds": spec.scaledown_window_seconds,
            "storage_gib_months": spec.storage_gib_months,
            "network_egress_gib": spec.network_egress_gib,
            "max_containers": spec.max_containers,
            "min_containers": spec.min_containers,
            "retries": spec.retries,
        },
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(approvals))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))

    order: list[str] = []

    def remote() -> str:
        order.append("remote")
        return "ok"

    # Hook fires inside guarded_remote after consume, before/at remote.
    register_remote_contact_hook(lambda: order.append("contact"))
    try:
        auth = Authorization(
            task_id="T005-B",
            run_id="T005-B-gpu-smoke",
            authorized_budget_usd=15.0,
            remaining_budget_usd=15.0,
            gpu_authorized=True,
        )
        assert run_authorized("gpu_smoke", auth, remote) == "ok"
        assert order == ["remote"]
        # Second use of same run_id must fail.
        with pytest.raises(PreflightError):
            run_authorized("gpu_smoke", auth, remote)
    finally:
        clear_remote_contact_hooks()


def test_budget_revision_fifteen() -> None:
    plan = t005b_cost_plan()
    assert plan["proposed_cumulative_budget_usd"] == 18.0
    assert PROPOSED_T005B_BUDGET_USD == 18.0
    assert "image_build" in plan["operations"]
    assert "checkpoint_download" in plan["operations"]
    assert "gpu_smoke" in plan["operations"]
    assert "volume_create" in plan["operations"]
    assert plan["operations"]["image_build"]["bound_reliable"] is False


def test_authorizations_t005b_recorded() -> None:
    text = (_repo() / "configs" / "authorizations.toml").read_text()
    assert "T005-B-total" in text
    assert "user+research-lead" in text
    assert "approvals = []" not in text
