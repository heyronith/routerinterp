"""T010-R3 execution-readiness correction. No paid GPU execution."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import pytest

from routerinterp.datasets.vad import EXPECTED_LEXICON_SHA256, extracted_root
from routerinterp.execution.approvals import Ledger, ledger_path
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.authorization import (
    budget_status,
    mocked_authorized_gate,
)
from routerinterp.representations.job import (
    MockModalExtractionBackend,
    execute_extraction_lifecycle,
    launch_modal_pretrained_extraction,
)
from routerinterp.representations.readiness import (
    evidence_dir_for_attempt,
    inspect_launch_sdk_surface,
    inspect_production_launch_path,
    inspect_remote_lexicon,
    monitor_root_for_attempt,
    new_attempt_id,
    production_noncompute_preflight,
    stage_verified_lexicon,
    volume_output_subdir_for_attempt,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CUMULATIVE_CEILING_USD,
    DENOISING_POOL,
    FULL_RUN_DISABLED,
    LEXICON_REMOTE_PATH,
    PRIMARY_POOL,
    R2_SMOKE_RUN_ID,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    T010_R2_ARCHIVE_COMMIT,
    T010_R3_ADDITIONAL_PAID_EXECUTION_AUTHORIZED,
    T010_R3_ARCHIVE_COMMIT,
    T010_R3_BASELINE,
    T010_R4_PAID_EXECUTION_AUTHORIZED,
)
from routerinterp.representations.tokenize import FixtureCharTokenizer
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn
from tests.test_t010 import smoke_fixture_rows


class _FakeEntry:
    def __init__(self, path: str) -> None:
        self.path = path


class FakeVolume:
    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.uploads: list[tuple[str, str]] = []

    def listdir(self, path: str) -> list[_FakeEntry]:
        prefix = path.rstrip("/") + "/"
        found = [
            _FakeEntry(remote)
            for remote in self.files
            if remote == path or remote.startswith(prefix)
        ]
        if not found and path not in self.files:
            raise FileNotFoundError(path)
        return found

    def read_file(self, path: str):
        if path not in self.files:
            raise FileNotFoundError(path)
        yield self.files[path]

    def batch_upload(self):
        volume = self

        class _Batch:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *args: object) -> None:
                return None

            def put_file(self_inner, local: str, remote: str) -> None:
                volume.files[remote] = Path(local).read_bytes()
                volume.uploads.append((local, remote))

        return _Batch()


def test_r3_baseline_no_additional_paid_execution() -> None:
    assert T010_R2_ARCHIVE_COMMIT == "09cbb25b59ab5394b0dd0c3e4a4fc2f55ad701d5"
    assert T010_R3_BASELINE == "09cbb25b59ab5394b0dd0c3e4a4fc2f55ad701d5"
    assert T010_R3_ARCHIVE_COMMIT == "526e20848e1d935da33d30d19393807f3215a33b"
    assert BASELINE == "a702058328c6b1e47325adbc477249584db101fa"
    assert T010_R3_ADDITIONAL_PAID_EXECUTION_AUTHORIZED is False
    assert T010_R4_PAID_EXECUTION_AUTHORIZED is True
    assert AUTHORIZED_EXPENDITURE_USD == 7.00
    assert CUMULATIVE_CEILING_USD == 16.00
    assert FULL_RUN_DISABLED is False
    assert SMOKE_PRIMARY_CATEGORIES == (
        "desperation",
        "relaxation",
        "calmness",
        "anxiety",
    )
    status = budget_status()
    assert status["gpu_jobs_authorized"] is True
    assert status["additional_paid_execution_authorized"] is True
    with pytest.raises(PreflightError, match="ROUTERINTERP_T010_EXECUTE"):
        launch_modal_pretrained_extraction(R2_SMOKE_RUN_ID)


def test_attempt_ids_isolate_monitor_output_and_evidence(tmp_path: Path) -> None:
    first = new_attempt_id()
    second = new_attempt_id()
    assert first != second
    assert monitor_root_for_attempt(first) != monitor_root_for_attempt(second)
    assert "routerinterp_t010_monitor/" + first in str(monitor_root_for_attempt(first))
    expected = f"t010/attempts/{first}/extraction"
    assert volume_output_subdir_for_attempt(first) == expected
    assert volume_output_subdir_for_attempt(first) != "t010/extraction"
    evidence = evidence_dir_for_attempt(first, root=tmp_path)
    assert evidence == tmp_path / "execution_records" / "t010_b_r1" / first


def test_lexicon_staging_reuses_matching_remote_file() -> None:
    local = extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"
    if not local.is_file():
        pytest.skip("local NRC lexicon is not present")
    volume = FakeVolume({LEXICON_REMOTE_PATH: local.read_bytes()})
    result = stage_verified_lexicon(volume)
    assert result["action"] == "reused"
    assert result["sha256"] == EXPECTED_LEXICON_SHA256
    assert volume.uploads == []


def test_lexicon_staging_rejects_mismatched_remote_file() -> None:
    local = extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"
    if not local.is_file():
        pytest.skip("local NRC lexicon is not present")
    volume = FakeVolume({LEXICON_REMOTE_PATH: b"not-the-lexicon"})
    with pytest.raises(PreflightError, match="checksum mismatch"):
        stage_verified_lexicon(volume)
    with pytest.raises(PreflightError, match="checksum mismatch"):
        inspect_remote_lexicon(volume)
    assert volume.uploads == []
    assert volume.files[LEXICON_REMOTE_PATH] == b"not-the-lexicon"


def test_lexicon_staging_uploads_only_when_absent() -> None:
    local = extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"
    if not local.is_file():
        pytest.skip("local NRC lexicon is not present")
    volume = FakeVolume()
    result = stage_verified_lexicon(volume)
    assert result["action"] == "uploaded"
    assert hashlib.sha256(volume.files[LEXICON_REMOTE_PATH]).hexdigest() == (
        EXPECTED_LEXICON_SHA256
    )


def test_launch_sdk_and_production_path_are_compatible() -> None:
    sdk = inspect_launch_sdk_surface()
    path = inspect_production_launch_path()
    assert sdk["ok"] is True
    assert sdk["sdk_version"] == "1.7.0"
    assert path["ok"] is True
    assert path["lexicon_staging_idempotent"] is True
    assert path["attempt_isolated_evidence"] is True
    assert path["additional_paid_execution_authorized"] is True


def test_noncompute_preflight_does_not_consume_ledger() -> None:
    before = {
        "consumed": dict(Ledger.load().consumed),
        "reserved": dict(Ledger.load().reserved),
    }
    report = production_noncompute_preflight(contact_modal=False)
    after = {
        "consumed": dict(Ledger.load().consumed),
        "reserved": dict(Ledger.load().reserved),
    }
    assert report["authorization_consumed"] is False
    assert report["gpu_jobs_executed"] is False
    assert report["paid_execution"] is False
    assert after == before
    source = inspect.getsource(execute_extraction_lifecycle)
    consume_at = source.index("_consume_gate_authorization")
    preflight_at = source.index("production_noncompute_preflight")
    assert preflight_at < consume_at


def test_mocked_lifecycle_uses_isolated_attempt_and_preserves_live_ledger(
    tmp_path: Path,
) -> None:
    live = ledger_path()
    existed = live.is_file()
    before_bytes = live.read_bytes() if existed else None
    before = {
        "consumed": dict(Ledger.load().consumed),
        "reserved": dict(Ledger.load().reserved),
    }
    model = build_tiny_huginn(seed=0, cfg=tiny_fixture_config(loop_times=4))
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    backend = MockModalExtractionBackend(model=model, tokenizer=tokenizer)
    rows = smoke_fixture_rows()
    result = execute_extraction_lifecycle(
        SMOKE_RUN_ID,
        gate=mocked_authorized_gate(ledger_path=tmp_path / "ledger.json"),
        backend=backend,
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        output_dir=tmp_path / "extract",
        git_commit_sha=BASELINE,
    )
    assert result["ok"] is True
    assert result["attempt_id"]
    after = {
        "consumed": dict(Ledger.load().consumed),
        "reserved": dict(Ledger.load().reserved),
    }
    assert after == before
    if existed:
        assert live.read_bytes() == before_bytes
    else:
        assert not live.is_file()
    tmp_ledger = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert SMOKE_RUN_ID in tmp_ledger["consumed"]
    assert R2_SMOKE_RUN_ID not in tmp_ledger["consumed"]


def test_historical_r2_evidence_preserved() -> None:
    summary = json.loads(
        Path("execution_records/t010_r2/summary.json").read_text(encoding="utf-8")
    )
    assert summary["ok"] is False
    assert summary["n_activation_vectors"] == 0
    assert Path("execution_records/t010/summary.json").is_file()
    assert Path("execution_records/t010_r1/summary.json").is_file()
    assert Path("execution_records/t010_r3/summary.json").is_file()
