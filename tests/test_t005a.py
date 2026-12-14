"""T005-A local CPU tests: pins, manifest integrity, adapter mocks, Modal guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    clear_remote_contact_hooks,
    function_kwargs_from_spec,
    register_remote_contact_hook,
)
from routerinterp.models.checkpoint import (
    assert_no_revision_fallback,
    verify_local_checkpoint,
)
from routerinterp.models.deps import dependency_summary, validate_dependency_pins
from routerinterp.models.estimate import (
    PROPOSED_T005B_BUDGET_USD,
    download_resource_spec,
    dry_run_t005b,
    smoke_resource_spec,
    t005b_cost_plan,
)
from routerinterp.models.huginn import (
    HuginnModelAdapter,
    NativeLoaderUnavailable,
    assert_architecture_matches,
    assert_batch_size_one,
    freeze_parameters,
)
from routerinterp.models.manifest import (
    ManifestError,
    canonical_json_bytes,
    manifest_digest,
    sha256_json,
    verify_artifact_directory,
)
from routerinterp.models.pins import load_huginn_pins, validate_pins
from routerinterp.models.smoke import acceptance_criteria_dict


def _repo() -> Path:
    return Path(__file__).resolve().parents[1]


def _build_synthetic_artifact(
    root: Path,
    *,
    checkpoint_id: str = "checkpoint_0119210",
    corrupt_file: str | None = None,
    omit_license: bool = False,
    extra_file: str | None = None,
    wrong_manifest_field: bool = False,
) -> str:
    """Create a tiny closed artifact layout with upstream manifest digest semantics."""
    root.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []

    license_bytes = b"Apache-2.0 synthetic fixture\n"
    tok_bytes = b'{"model":"synthetic-tokenizer"}'
    weight_bytes = b"not-real-weights"

    if not omit_license:
        (root / "LICENSE").write_bytes(license_bytes)
        files.append(
            {
                "path": "LICENSE",
                "size_bytes": len(license_bytes),
                "sha256": hashlib.sha256(license_bytes).hexdigest(),
            }
        )

    tok_path = root / "tokenizer" / "tokenizer.json"
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok_path.write_bytes(tok_bytes)
    files.append(
        {
            "path": "tokenizer/tokenizer.json",
            "size_bytes": len(tok_bytes),
            "sha256": hashlib.sha256(tok_bytes).hexdigest(),
        }
    )

    weight_path = root / "model.safetensors"
    weight_path.write_bytes(weight_bytes)
    files.append(
        {
            "path": "model.safetensors",
            "size_bytes": len(weight_bytes),
            "sha256": hashlib.sha256(weight_bytes).hexdigest(),
        }
    )

    if corrupt_file == "model.safetensors":
        weight_path.write_bytes(b"corrupted")

    if extra_file:
        (root / extra_file).write_bytes(b"unexpected")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "release": "paper-part1",
        "format": "xllm-native-bf16-safetensors",
        "source": {"checkpoint_id": checkpoint_id},
        "files": files,
    }
    digest = sha256_json({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    # Prefer shared helper; keep explicit for clarity in fixture.
    assert digest == manifest_digest(manifest)
    if wrong_manifest_field:
        manifest["manifest_sha256"] = "0" * 64
    else:
        manifest["manifest_sha256"] = digest

    (root / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return digest


def test_pins_match_approved_identifiers() -> None:
    pins = load_huginn_pins()
    validate_pins(pins)
    assert pins.hub_id == "IFM/LoopedLM-P1-moe-huginn-500b"
    assert pins.hub_revision == "f1321d5272a11348d5093ad7ab1d310eb9de2e11"
    assert pins.checkpoint_id == "checkpoint_0119210"
    assert pins.manifest_sha256 == (
        "9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421"
    )
    assert pins.code_commit == "755c7b3a91081fe0f83500eabd53bd2490b8b745"
    assert pins.xllm_commit == pins.code_commit
    assert pins.loader == "xllm.paper_part1.native_inference.load_native_model"
    assert pins.native_loader == pins.loader
    assert pins.loop_times == 8
    assert pins.preferred_gpu == "L40S"  # T005-P-R1 feasibility default
    assert pins.require_flash_attention_3 is True


def test_manifest_digest_is_not_raw_file_hash(tmp_path: Path) -> None:
    digest = _build_synthetic_artifact(tmp_path / "art")
    raw = (tmp_path / "art" / "artifact_manifest.json").read_bytes()
    raw_hash = hashlib.sha256(raw).hexdigest()
    assert digest != raw_hash
    manifest = json.loads(raw)
    assert manifest_digest(manifest) == digest
    # Canonical encoding without the digest field must match.
    payload = dict(manifest)
    payload.pop("manifest_sha256")
    assert hashlib.sha256(canonical_json_bytes(payload)).hexdigest() == digest


def test_verify_artifact_success_and_failures(tmp_path: Path) -> None:
    art = tmp_path / "ok"
    digest = _build_synthetic_artifact(art)
    verified = verify_artifact_directory(
        art,
        expected_manifest_sha256=digest,
        expected_checkpoint_id="checkpoint_0119210",
    )
    assert verified["manifest_sha256"] == digest

    bad_hash = tmp_path / "bad_hash"
    dig_bad = _build_synthetic_artifact(bad_hash, corrupt_file="model.safetensors")
    with pytest.raises(ManifestError, match="size mismatch|SHA-256 mismatch"):
        verify_artifact_directory(
            bad_hash,
            expected_manifest_sha256=dig_bad,
            expected_checkpoint_id="checkpoint_0119210",
        )

    # Same-size corruption trips the digest check specifically.
    same_size = tmp_path / "same_size"
    dig_same = _build_synthetic_artifact(same_size)
    (same_size / "model.safetensors").write_bytes(b"xxxxxxxxxxxxxxxx")  # 16 bytes
    with pytest.raises(ManifestError, match="SHA-256 mismatch"):
        verify_artifact_directory(
            same_size,
            expected_manifest_sha256=dig_same,
            expected_checkpoint_id="checkpoint_0119210",
        )

    wrong_id = tmp_path / "wrong_id"
    other = _build_synthetic_artifact(wrong_id, checkpoint_id="checkpoint_0000000")
    with pytest.raises(ManifestError, match="checkpoint_id"):
        verify_artifact_directory(
            wrong_id,
            expected_manifest_sha256=other,
            expected_checkpoint_id="checkpoint_0119210",
        )

    wrong_field = tmp_path / "wrong_field"
    _build_synthetic_artifact(wrong_field, wrong_manifest_field=True)
    with pytest.raises(ManifestError, match="manifest SHA-256 mismatch"):
        verify_artifact_directory(
            wrong_field,
            expected_manifest_sha256=digest,
            expected_checkpoint_id="checkpoint_0119210",
        )

    extra = tmp_path / "extra"
    dig2 = _build_synthetic_artifact(extra, extra_file="stray.bin")
    with pytest.raises(ManifestError, match="unexpected file"):
        verify_artifact_directory(
            extra,
            expected_manifest_sha256=dig2,
            expected_checkpoint_id="checkpoint_0119210",
        )

    no_license = tmp_path / "no_license"
    dig3 = _build_synthetic_artifact(no_license, omit_license=True)
    with pytest.raises(ManifestError, match="LICENSE"):
        verify_artifact_directory(
            no_license,
            expected_manifest_sha256=dig3,
            expected_checkpoint_id="checkpoint_0119210",
            require_license=True,
        )


def test_verify_local_checkpoint_uses_approved_pins(tmp_path: Path) -> None:
    pins = load_huginn_pins()
    art = tmp_path / "pinned"
    # Fixture digest will not match the real approved pin — expect failure.
    _build_synthetic_artifact(art)
    with pytest.raises(ManifestError, match="does not match approved pin"):
        verify_local_checkpoint(art, pins)


def test_no_revision_fallback() -> None:
    assert_no_revision_fallback("abc", "abc")
    with pytest.raises(ManifestError, match="silent fallback"):
        assert_no_revision_fallback("abc", "def")


def test_adapter_mock_loader_and_logits(tmp_path: Path) -> None:
    pins = load_huginn_pins()
    art = tmp_path / "mock"
    art.mkdir()

    class FakeParam:
        def __init__(self) -> None:
            self.requires_grad = True
            self.device = "cpu"

        def requires_grad_(self, value: bool) -> None:
            self.requires_grad = value

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...], fill: float = 0.0) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self._fill = fill

        def __getitem__(self, item: Any) -> FakeTensor:
            # logits[:, -1, :] → (batch, vocab)
            return FakeTensor((self.shape[0], self.shape[-1]), fill=self._fill)

        def all(self) -> bool:
            return True

    class FakeTorch:
        long = "long"
        float32 = "float32"

        @staticmethod
        def tensor(
            data: list[Any], device: str | None = None, dtype: Any = None
        ) -> Any:
            return SimpleNamespace(
                shape=(len(data), len(data[0])),
                device=device,
                dtype=dtype,
            )

        @staticmethod
        def inference_mode() -> Any:
            class _CM:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *args: object) -> None:
                    return None

            return _CM()

        @staticmethod
        def isfinite(_tensor: Any) -> FakeTensor:
            return FakeTensor((1,), fill=1.0)

    class FakeModel:
        def __init__(self) -> None:
            self.training = True
            self._param = FakeParam()

        def parameters(self):  # noqa: ANN204
            yield self._param

        def eval(self) -> None:
            self.training = False

        def __call__(self, tokens: Any, multi_segments: bool = False) -> Any:
            assert multi_segments is False
            batch, seq = tokens.shape
            assert batch == 1
            logits = FakeTensor((batch, seq, pins.vocab_size), fill=1.0)
            return logits, None, None

    class FakeTok:
        def encode(
            self, text: str, *, bos: bool = True, eos: bool = False
        ) -> list[int]:
            return [1, 2, 3] if bos else [2, 3]

        def decode(self, tokens: list[int]) -> str:
            return " ".join(str(t) for t in tokens)

    config = SimpleNamespace(
        arch=pins.arch,
        num_layers=pins.num_layers,
        huginn_prelude_layers=pins.huginn_prelude_layers,
        huginn_recurrent_layers=pins.huginn_recurrent_layers,
        huginn_coda_layers=pins.huginn_coda_layers,
        loop_times=pins.loop_times,
        model_dim=pins.model_dim,
        num_experts=pins.num_experts,
        num_activated_experts=pins.num_activated_experts,
        vocab_size=pins.vocab_size,
    )

    def fake_loader(_root: Path, *, device: str | None = None) -> tuple[Any, Any, Any]:
        return FakeModel(), FakeTok(), config

    adapter = HuginnModelAdapter(pins=pins)
    loaded = adapter.load(art, skip_integrity=True, loader=fake_loader)
    assert loaded.model.training is False
    assert loaded.model._param.requires_grad is False
    tokens = adapter.tokenize("Hello")
    assert tokens == [1, 2, 3]
    logits = adapter.next_token_logits(tokens, torch_module=FakeTorch())
    assert tuple(logits.shape) == (1, pins.vocab_size)


def test_architecture_and_batch_guards() -> None:
    pins = load_huginn_pins()
    good = SimpleNamespace(
        arch=pins.arch,
        num_layers=pins.num_layers,
        huginn_prelude_layers=pins.huginn_prelude_layers,
        huginn_recurrent_layers=pins.huginn_recurrent_layers,
        huginn_coda_layers=pins.huginn_coda_layers,
        loop_times=pins.loop_times,
        model_dim=pins.model_dim,
        num_experts=pins.num_experts,
        num_activated_experts=pins.num_activated_experts,
        vocab_size=pins.vocab_size,
    )
    assert_architecture_matches(good, pins)
    bad = SimpleNamespace(**{**good.__dict__, "loop_times": 1})
    with pytest.raises(RuntimeError, match="does not match"):
        assert_architecture_matches(bad, pins)
    assert_batch_size_one(1)
    with pytest.raises(ValueError, match="batch size"):
        assert_batch_size_one(2)


def test_freeze_parameters() -> None:
    class P:
        def __init__(self) -> None:
            self.requires_grad = True

        def requires_grad_(self, value: bool) -> None:
            self.requires_grad = value

    class M:
        def __init__(self) -> None:
            self.p = P()

        def parameters(self):  # noqa: ANN204
            yield self.p

    model = M()
    freeze_parameters(model)
    assert model.p.requires_grad is False


def test_dependency_pins_consistent() -> None:
    data = validate_dependency_pins()
    summary = dependency_summary()
    assert data["meta"]["image_built"] is False
    assert data["meta"]["weights_downloaded"] is False
    assert summary["pytorch"] == "2.11.0+cu128"
    assert summary["flash_attention"] == "3.0.0"
    assert summary["xllm_commit"] == load_huginn_pins().code_commit


def test_resource_spec_consistency_with_modal_module() -> None:
    import modal_jobs.huginn_integration as huginn_job

    huginn_job.assert_function_kwargs_match_specs()
    assert huginn_job.DOWNLOAD_SPEC == download_resource_spec()
    assert huginn_job.SMOKE_SPEC == smoke_resource_spec()
    assert huginn_job.DOWNLOAD_KWARGS == function_kwargs_from_spec(
        download_resource_spec()
    )
    assert huginn_job.SMOKE_KWARGS == function_kwargs_from_spec(smoke_resource_spec())
    assert "gpu" not in huginn_job.DOWNLOAD_KWARGS
    assert huginn_job.SMOKE_KWARGS["gpu"] == "H100"
    assert huginn_job.SMOKE_KWARGS["retries"] == 0
    assert huginn_job.SMOKE_KWARGS["max_containers"] == 1
    source = (_repo() / "modal_jobs" / "huginn_integration.py").read_text()
    assert "create_if_missing=False" in source
    assert "Volume.objects.create" in source
    assert "web_endpoint" not in source
    assert "schedule" not in source


def test_missing_authorization_rejected() -> None:
    import modal_jobs.huginn_integration as huginn_job

    contacts: list[str] = []
    register_remote_contact_hook(lambda: contacts.append("remote"))
    try:
        auth = Authorization(
            task_id="T005-B",
            run_id="T005-B-checkpoint-download",
            authorized_budget_usd=0.0,
            remaining_budget_usd=0.0,
        )
        with pytest.raises(PreflightError):
            huginn_job.submit_download(auth)
        with pytest.raises(PreflightError):
            huginn_job.submit_smoke(
                Authorization(
                    task_id="T005-B",
                    run_id="T005-B-gpu-smoke",
                    authorized_budget_usd=0.0,
                    remaining_budget_usd=0.0,
                )
            )
        assert contacts == []
    finally:
        clear_remote_contact_hooks()


def test_dry_run_t005b_blocked_and_local() -> None:
    contacts: list[str] = []
    register_remote_contact_hook(lambda: contacts.append("remote"))
    try:
        report = dry_run_t005b()
        plan = report["plan"]
        assert plan["proposed_budget_usd"] == PROPOSED_T005B_BUDGET_USD
        assert plan["proposed_cumulative_budget_usd"] == 18.0
        assert plan["combined_run_estimate_usd"] < PROPOSED_T005B_BUDGET_USD
        assert report["download_dry_run"]["would_contact_modal"] is False
        assert report["smoke_dry_run"]["would_contact_modal"] is False
        assert report["download_dry_run"]["submission_allowed"] is False
        assert report["smoke_dry_run"]["submission_allowed"] is False
        assert contacts == []
        full = t005b_cost_plan()
        assert "cpu_download_and_integrity" in full["phases"]
        assert full["hf_secret"]["never_log_token"] is True
    finally:
        clear_remote_contact_hooks()


def test_acceptance_criteria_planned_only() -> None:
    criteria = acceptance_criteria_dict()
    assert criteria["status"] == "planned_not_executed"
    assert criteria["criteria"]["actual_h100_hardware"] is True
    assert "Hello" in criteria["prompts"]


def test_import_safety_without_xllm() -> None:
    # Package import must succeed without xLLM/CUDA installed.
    import routerinterp.models as models
    import routerinterp.models.huginn as huginn

    assert models.HuginnModelAdapter is huginn.HuginnModelAdapter
    with pytest.raises(NativeLoaderUnavailable):
        huginn.require_xllm()


def test_authorizations_t005b_campaign_present() -> None:
    text = (_repo() / "configs" / "authorizations.toml").read_text()
    assert "T005-B-total" in text
    assert "T005-B-gpu-smoke" in text
    assert "max_budget_usd = 18.0" in text
    assert "T005-B-image-build-R4" in text
    assert "4.25055" in text
    assert "HF_TOKEN" not in text
    assert "sk-" not in text


def test_huginn_integration_import_does_not_contact_modal() -> None:
    contacts: list[str] = []
    register_remote_contact_hook(lambda: contacts.append("remote"))
    try:
        import modal_jobs.huginn_integration as huginn_job

        plan = huginn_job.integration_plan()
        assert plan["executed"] is False
        assert plan["campaign_authorization_required"] is True
        assert contacts == []
    finally:
        clear_remote_contact_hooks()
