"""T005-A-R3 regressions: SDK registration, campaign auth, image reuse, FA3 flag."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from routerinterp.execution.approvals import write_approvals
from routerinterp.execution.budget import Authorization, PreflightError
from routerinterp.execution.lifecycle import (
    consume_authorization,
    load_image_record,
    lookup_campaign_authorization,
    require_authorization,
    save_image_record,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.models.constraints import parse_gpu_constraints
from routerinterp.models.estimate import smoke_resource_spec
from routerinterp.models.fa3 import FA3BackendError, verify_fa3_backend
from routerinterp.models.manifest import sha256_json
from routerinterp.models.pins import load_huginn_pins
from routerinterp.models.smoke import execute_smoke_suite
from tests.helpers import (
    campaign_approval_row,
    default_approval_row,
    write_t005b_approvals,
)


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


def test_real_sdk_constructs_cpu_and_gpu_runtimes() -> None:
    """No mocks: real pinned Modal SDK registers module-level functions locally."""
    import modal
    import modal_jobs.huginn_integration as huginn_job

    assert modal.__version__ == huginn_job.PINNED_MODAL_SDK
    report = huginn_job.construct_runtimes_locally()
    assert report["authenticated"] is False
    assert report["remote_execution"] is False
    assert report["cpu_function"] == "download_and_verify_checkpoint_job"
    assert report["gpu_function"] == "huginn_smoke_test"
    assert "." not in report["cpu_function"]
    assert "." not in report["gpu_function"]
    assert report["gpu_image_mode"] == "definition"
    assert report["constraints"]["pinned"]["torch"] == "2.11.0"
    assert "transformers" in report["constraints"]["unresolved"]


def test_missing_campaign_authorization_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    smoke = smoke_resource_spec()
    # Per-operation only — no T005-B-total.
    write_approvals(
        tmp_path / "auth.toml",
        [
            default_approval_row(
                task_id="T005-B",
                run_id="T005-B-gpu-smoke",
                max_budget_usd=15.0,
                gpu="H100",
                max_runtime_seconds=smoke.max_runtime_seconds,
                max_cpu_cores=smoke.cpu_cores,
                max_memory_gib=smoke.memory_gib,
                startup_timeout_seconds=smoke.startup_timeout_seconds,
                startup_overhead_seconds=smoke.startup_overhead_seconds,
                scaledown_window_seconds=smoke.scaledown_window_seconds,
                storage_gib_months=smoke.storage_gib_months,
                network_egress_gib=smoke.network_egress_gib,
            )
        ],
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "auth.toml"))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    with pytest.raises(PreflightError, match="campaign authorization"):
        lookup_campaign_authorization()
    with pytest.raises(PreflightError, match="campaign authorization"):
        require_authorization(
            "gpu_smoke",
            Authorization(
                task_id="T005-B",
                run_id="T005-B-gpu-smoke",
                authorized_budget_usd=15.0,
            ),
        )


def test_expired_campaign_authorization_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    smoke = smoke_resource_spec()
    expired = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    write_t005b_approvals(
        tmp_path / "auth.toml",
        campaign={"expires_at": expired, "max_budget_usd": 15.0},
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
    with pytest.raises(PreflightError, match="Expired T005-B campaign"):
        consume_authorization(
            "gpu_smoke",
            Authorization(
                task_id="T005-B",
                run_id="T005-B-gpu-smoke",
                authorized_budget_usd=15.0,
            ),
        )


def test_gpu_smoke_refuses_silent_rebuild_without_cached_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import modal_jobs.huginn_integration as huginn_job

    huginn_job.reset_runtimes()
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(tmp_path / "auth.toml"))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    # Point image store at empty tmp location via monkeypatch of store path.
    store = tmp_path / "image_ids.json"
    monkeypatch.setattr(
        "routerinterp.execution.lifecycle.image_id_store_path",
        lambda: store,
    )
    with pytest.raises(PreflightError, match="refusing silent heavyweight rebuild"):
        huginn_job.get_gpu_runtime(allow_rebuild=False)


def test_image_reuse_reattaches_configs_for_matching_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import modal
    import modal_jobs.huginn_integration as huginn_job

    huginn_job.reset_runtimes()
    store = tmp_path / "image_ids.json"
    monkeypatch.setattr(
        "routerinterp.execution.lifecycle.image_id_store_path",
        lambda: store,
    )
    record = {
        "image_id": "im-test-reuse",
        "recipe_hash": huginn_job.image_recipe_hash(),
        "config_hashes": huginn_job.approved_config_hashes(),
    }
    save_image_record("gpu", record)
    loaded = load_image_record("gpu")
    assert loaded is not None
    assert loaded["image_id"] == "im-test-reuse"

    img, meta = huginn_job.resolve_gpu_image(
        modal, allow_rebuild=False, image_id=None
    )
    assert meta["mode"] == "reuse"
    assert meta["reattached_configs"] is True
    assert img is not None


def test_constraints_applied_and_classified() -> None:
    import modal_jobs.huginn_integration as huginn_job

    parsed = parse_gpu_constraints()
    assert parsed["pinned"]["torch"] == "2.11.0"
    assert parsed["pinned"]["huggingface_hub"] == "2.7.0"
    assert parsed["unresolved"]["transformers"] == "unpinned"
    assert "typeguard>=4.5.0" in parsed["unresolved"]
    recipe = huginn_job.image_recipe()
    assert recipe["constraints_applied_during_image_build"] is True
    assert recipe["pinned_packages"]["torch"] == "2.11.0"
    assert "transformers" in recipe["unresolved_packages"]
    source = (_repo() / "modal_jobs" / "huginn_integration.py").read_text()
    assert "CONSTRAINTS_REMOTE" in source
    assert 'extra_options=f"-c {CONSTRAINTS_REMOTE}"' in source
    assert "pip_install" in source


def test_fa3_unavailable_xllm_flag_fails_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_FLASH_ATTENTION_3", "true")
    monkeypatch.delenv("ENABLE_FLASH_ATTENTION_4", raising=False)

    import sys

    class FakeC:
        pass

    class FakeOps:
        class flash_attn_3:
            fwd = object()

    monkeypatch.setitem(sys.modules, "flash_attn_3", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "flash_attn_3._C", FakeC())
    torch = SimpleNamespace(ops=FakeOps())
    with pytest.raises(FA3BackendError, match="selection flag unavailable"):
        verify_fa3_backend(torch_module=torch, require_xllm_flag=True)

    # Isolated test interface: inject mock flash module.
    evidence = verify_fa3_backend(
        torch_module=torch,
        require_xllm_flag=True,
        xllm_flash_module=SimpleNamespace(FLASH_ATTN_3=True),
    )
    assert evidence["accepted"] is True
    assert evidence["xllm_flash_attn_3_flag"] is True


def test_env_sha_cannot_override_verified_git(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sha, tree = require_verified_git_sha(allow_dirty=True)
    assert len(sha) == 40
    monkeypatch.setenv("ROUTERINTERP_GIT_SHA", "a" * 40)
    with pytest.raises(PreflightError, match="does not match verified"):
        require_verified_git_sha(allow_dirty=True)
    monkeypatch.setenv("ROUTERINTERP_GIT_SHA", sha)
    matched, _ = require_verified_git_sha(allow_dirty=True)
    assert matched == sha
    _ = tree


def test_failed_smoke_manifest_hash_matches_final_bytes(tmp_path: Path) -> None:
    from dataclasses import replace

    pins = load_huginn_pins()
    digest = _synth_artifact(tmp_path / "art")
    synth = replace(pins, manifest_sha256=digest)

    class FakeParam:
        requires_grad = False
        dtype = "float32"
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
    manifest_path = next(
        p for p in result.artifact_paths if p.endswith(".manifest.json")
    )
    written = Path(manifest_path).read_bytes()
    assert result.artifact_hashes[manifest_path] == hashlib.sha256(
        written
    ).hexdigest()


def test_entrypoint_plan_lists_invocations() -> None:
    from routerinterp.execution.t005b_ops import cmd_plan

    plan = cmd_plan()
    assert plan["would_contact_modal"] is False
    assert "volume-create" in plan["invocations"]
    assert plan["campaign_run_id"] == "T005-B-total"
    assert campaign_approval_row()["run_id"] == "T005-B-total"
