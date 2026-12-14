"""T005-S2-D-R1 — Complete behavioral pilot integration (local; $0)."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.execution.budget import Authorization
from routerinterp.fidelity.cache_boundary import (
    BOUNDARY_COMPLETED_RECURRENCES,
    local_boundary4_smoke,
    validate_h1_and_h2_at_boundary4,
)
from routerinterp.fidelity.datasets import (
    ARC_EASY_HF_REVISION,
    HELLASWAG_HF_REVISION,
    PILOT_N,
    acquire_pilot_datasets,
    normalize_arc_easy_row,
    normalize_hellaswag_row,
    pinned_benchmark_datasets,
)
from routerinterp.fidelity.pilot import (
    behavioral_pilot_readiness_report,
)
from routerinterp.fidelity.pilot_job import (
    accept_pilot_remote_result,
    run_local_synthetic_pilot_job,
)
from routerinterp.fidelity.prepare_s2d_r1 import (
    BASELINE_SHA,
    build_s2d_r1_report,
    verify_t005s2d_artifact_hashes,
    write_s2d_r1_artifacts,
)
from routerinterp.models.pilot_estimate import (
    PILOT_CEILING_USD,
    PILOT_RUN_ID,
    PILOT_TASK_ID,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def test_baseline_matches_authorization() -> None:
    assert BASELINE_SHA == "961b644108b0dc76c78d6839c87204cb76de9302"


def test_corrected_hub_revisions() -> None:
    assert HELLASWAG_HF_REVISION == "218ec52e09a7e7462a5400043bb9a69a41d06b76"
    assert ARC_EASY_HF_REVISION == "210d026faf9955653af8916fad021475a3f00453"
    pins = pinned_benchmark_datasets()
    assert pins["hellaswag"]["hf_revision"] == HELLASWAG_HF_REVISION
    assert pins["arc_easy"]["hf_revision"] == ARC_EASY_HF_REVISION


def test_normalize_preserves_original_item_ids() -> None:
    hs = normalize_hellaswag_row(
        {
            "ind": 4242,
            "activity_label": "X",
            "ctx_a": "a",
            "ctx_b": "b",
            "endings": ["1", "2", "3", "4"],
            "label": 1,
        },
        row_index=7,
    )
    assert hs["item_id"] == 4242
    assert hs["index"] == 7
    arc = normalize_arc_easy_row(
        {
            "id": "Mercury_SC_4155",
            "question": "Q?",
            "choices": {"text": ["a", "b", "c", "d"], "label": ["A", "B", "C", "D"]},
            "answerKey": "C",
        },
        row_index=3,
    )
    assert arc["item_id"] == "Mercury_SC_4155"
    assert arc["label"] == "C"


def test_h1_and_h2_boundary4_and_recurrent_core() -> None:
    assert BOUNDARY_COMPLETED_RECURRENCES == 4
    smoke = local_boundary4_smoke(seed=1)
    assert smoke["ok"] is True
    assert smoke["h1_cache_boundary"]["ok"] is True
    assert smoke["h2_cache_boundary"]["ok"] is True
    assert smoke["h1_cache_boundary"]["prefix_kind"] == "h1_three_layer"
    assert smoke["h2_cache_boundary"]["prefix_kind"] == "h2_full_tail"
    routing = smoke["routing_vs_reference"]
    assert routing["ok"] is True
    assert routing["activation_source"] == "recurrent_core_post_attention"
    assert all(r["not_synthetic_prelude"] for r in routing["reports"])
    cfg = tiny_fixture_config(loop_times=8)
    model = build_tiny_huginn(seed=2, cfg=cfg)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 5))
    bundle = validate_h1_and_h2_at_boundary4(model, tokens)
    assert bundle["ok"] is True


def test_synthetic_pilot_job_path(tmp_path: Path) -> None:
    result = run_local_synthetic_pilot_job(fixture_dir=tmp_path / "fixtures", seed=0)
    assert result["status"] == "ok"
    assert result["acceptance_checks"]["all_passed"] is True
    assert result["benchmark_results"]["hellaswag"]["n"] == 8
    assert result["benchmark_results"]["arc_easy"]["paired_item_alignment_ok"] is True
    hs_ids = [d["item_id"] for d in result["benchmark_results"]["hellaswag"]["details"]]
    assert hs_ids == list(range(1000, 1008))
    arc_ids = [
        d["item_id"]
        for d in result["benchmark_results"]["arc_easy"]["baseline"]["details"]
    ]
    assert arc_ids == [f"synth_{i}" for i in range(8)]
    accept_pilot_remote_result(result, expected_n=8)


def test_accept_rejects_missing_benchmarks() -> None:
    with pytest.raises(RuntimeError, match="missing benchmark"):
        accept_pilot_remote_result(
            {
                "status": "ok",
                "acceptance_checks": {"all_passed": True},
                "benchmark_results": None,
                "cache_boundary_bundle": {"ok": True},
                "report": {"arc_easy": {"paired_item_alignment": {"ok": True}}},
            }
        )
    with pytest.raises(RuntimeError, match="acceptance checks failed"):
        accept_pilot_remote_result(
            {
                "status": "ok",
                "acceptance_checks": {"all_passed": False},
                "benchmark_results": {
                    "hellaswag": {"n": 1},
                    "arc_easy": {"delta_pp": 0},
                },
                "cache_boundary_bundle": {"ok": True},
                "report": {"arc_easy": {"paired_item_alignment": {"ok": True}}},
            }
        )


def test_acquire_pilot_datasets_records_hashes(tmp_path: Path) -> None:
    try:
        data = acquire_pilot_datasets(cache_root=tmp_path / "ds", force=False)
    except Exception as exc:  # noqa: BLE001 — Hub optional in CI
        pytest.skip(f"Hub acquire unavailable: {exc}")
    assert data["downloaded"] is True
    assert data["pilot_n"] == PILOT_N
    hs = data["hellaswag"]
    arc = data["arc_easy"]
    assert hs["hf_revision"] == HELLASWAG_HF_REVISION
    assert arc["hf_revision"] == ARC_EASY_HF_REVISION
    assert hs["dataset_bytes_hash_status"] == "recorded"
    assert len(hs["parquet_sha256"]) == 64
    assert len(hs["normalized_sha256"]) == 64
    assert len(arc["parquet_sha256"]) == 64
    assert Path(hs["acquisition"]["normalized_jsonl"]).is_file()
    assert Path(arc["acquisition"]["normalized_jsonl"]).is_file()
    # Idempotent second call.
    again = acquire_pilot_datasets(cache_root=tmp_path / "ds", force=False)
    assert again["hellaswag"]["normalized_sha256"] == hs["normalized_sha256"]


def test_historical_s2d_evidence_preserved() -> None:
    check = verify_t005s2d_artifact_hashes()
    assert check["ok"] is True
    assert check["preserved_historical_evidence"] is True


def test_authorization_activated_for_s2e() -> None:
    matches = [
        r
        for r in load_approvals()
        if r.task_id == PILOT_TASK_ID and r.run_id == PILOT_RUN_ID
    ]
    assert len(matches) == 1
    assert matches[0].status == "active"
    assert matches[0].max_budget_usd == PILOT_CEILING_USD == 2.0
    assert is_activatable(matches[0]) is True
    from modal_jobs.pilot_runtime import require_active_pilot_auth

    require_active_pilot_auth()


def test_execute_mocked_modal_full_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guarded execute lifecycle with mocked Modal (no paid launch)."""
    import modal_jobs.pilot_runtime as pipeline

    auth_path = tmp_path / "auth.toml"
    ledger_path = tmp_path / "ledger.json"
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    final_dir = tmp_path / "final"
    final_dir.mkdir()
    # Activate pilot auth only for this mocked path test.
    auth_path.write_text(
        "\n".join(
            [
                'workspace_binding = "ronithworks"',
                "approvals = [",
                '  { task_id = "T005-S2-D", '
                'run_id = "T005-S2-D-l40s-behavioral-pilot", '
                'approved_by = "user+research-lead", max_budget_usd = 2.0, '
                "max_runtime_seconds = 900.0, max_cpu_cores = 8.0, "
                'max_memory_gib = 48.0, gpu = "L40S", max_containers = 1, '
                "min_containers = 0, retries = 0, "
                "scaledown_window_seconds = 10.0, "
                "startup_timeout_seconds = 300.0, "
                "startup_overhead_seconds = 300.0, storage_gib_months = 0.0, "
                "network_egress_gib = 0.5, "
                'expires_at = "2026-12-31T23:59:59+00:00", '
                'workspace_id = "ronithworks", status = "active" },',
                "]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ROUTERINTERP_APPROVALS", str(auth_path))
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_path))
    monkeypatch.setenv("ROUTERINTERP_S0_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("ROUTERINTERP_S0_FINAL_RECORDS_DIR", str(final_dir))

    from routerinterp.execution.approvals import Ledger

    Ledger(reserved={}, consumed={}).save(ledger_path)
    monkeypatch.setattr(pipeline, "assert_checkpoint_acquired", lambda: None)
    monkeypatch.setattr(pipeline, "_git_sha", lambda: "a" * 40)
    monkeypatch.setattr(
        pipeline,
        "_pilot_evidence_dir",
        lambda root=None: tmp_path / "pilot_evidence",
    )
    (tmp_path / "pilot_evidence").mkdir(parents=True, exist_ok=True)

    synth = run_local_synthetic_pilot_job(fixture_dir=tmp_path / "fixtures", seed=0)
    monkeypatch.setattr(
        pipeline,
        "accept_pilot_remote_result",
        lambda result: accept_pilot_remote_result(result, expected_n=8),
    )

    class _App:
        app_id = "ap-pilot-mock-00000001"

        @contextmanager
        def run(self):
            yield self

    class _Volume:
        def hydrate(self) -> None:
            return None

        def info(self) -> Any:
            return SimpleNamespace(name="routerinterp-models")

    class _OkJob:
        def remote(self) -> dict[str, Any]:
            return synth

    monkeypatch.setattr(
        pipeline,
        "get_pilot_runtime",
        lambda: {
            "app": _App(),
            "models_volume": _Volume(),
            "l40s_behavioral_pilot_job": _OkJob(),
            "image_id": "im-mock",
            "source_attach": ["routerinterp"],
        },
    )
    # consume_pilot_authorization imports assert_live_workspace from s0_lifecycle
    monkeypatch.setattr(
        "routerinterp.execution.s0_lifecycle.assert_live_workspace",
        lambda: "ronithworks",
    )

    ok = pipeline.execute_l40s_behavioral_pilot(
        Authorization(task_id=PILOT_TASK_ID, run_id=PILOT_RUN_ID)
    )
    assert ok["status"] == "ok"
    assert ok["result"]["acceptance_checks"]["all_passed"] is True
    assert (final_dir / "t005s2d_behavioral_pilot_result.json").is_file()

    # Missing benchmarks must fail acceptance.
    class _BadJob:
        def remote(self) -> dict[str, Any]:
            bad = dict(synth)
            bad["benchmark_results"] = None
            bad["acceptance_checks"] = {
                **synth["acceptance_checks"],
                "hellaswag_present": False,
                "all_passed": False,
            }
            return bad

    # Fresh auth/ledger for second consume.
    Ledger(reserved={}, consumed={}).save(ledger_path)
    auth_path.write_text(auth_path.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(
        pipeline,
        "get_pilot_runtime",
        lambda: {
            "app": _App(),
            "models_volume": _Volume(),
            "l40s_behavioral_pilot_job": _BadJob(),
            "image_id": "im-mock",
            "source_attach": ["routerinterp"],
        },
    )
    with pytest.raises(RuntimeError, match="missing|acceptance"):
        pipeline.execute_l40s_behavioral_pilot(
            Authorization(task_id=PILOT_TASK_ID, run_id=PILOT_RUN_ID)
        )


def test_readiness_and_artifacts_with_acquire(tmp_path: Path) -> None:
    try:
        report = behavioral_pilot_readiness_report(acquire_datasets=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Hub acquire unavailable: {exc}")
    if not report.get("datasets", {}).get("downloaded"):
        pytest.skip("datasets not downloaded")
    assert report["proposed_authorization"]["status"] == "active"
    assert report["local_smoke"]["ok"] is True
    assert report["datasets"]["hellaswag"]["dataset_bytes_hash_status"] == "recorded"
    out = write_s2d_r1_artifacts(out_dir=tmp_path / "artifacts")
    assert (tmp_path / "artifacts" / "SUMMARY.json").is_file()
    assert (tmp_path / "artifacts" / "datasets.json").is_file()
    assert (tmp_path / "artifacts" / "integration.json").is_file()
    assert out["artifact_count"] >= 8


def test_s2d_r1_report_ok() -> None:
    try:
        report = build_s2d_r1_report()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"R1 report requires local Hub cache: {exc}")
    if not report.get("readiness", {}).get("datasets", {}).get("downloaded"):
        pytest.skip("datasets not downloaded")
    assert report["authorization_usd"] == 0
    assert report["baseline"] == BASELINE_SHA
    assert report["proposed_authorization"]["status"] == "active"
    assert report["integration"]["paid_launch"] is False
    assert report["ci"]["t005s2d_artifact_hashes_preserved"]["ok"] is True
    assert report["readiness"]["local_smoke"]["ok"] is True
