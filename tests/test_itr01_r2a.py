"""ITR-01-R2-A — evidence analysis and failure diagnosis tests ($0)."""

from __future__ import annotations

import lzma
from pathlib import Path

import pytest

from routerinterp.fidelity.analyze_itr01_r2a import (
    BASELINE_SHA,
    EXPECTED_RAW_SHA256,
    aggregate_candidate,
    path_c_satisfies_preregistered,
    verify_compressed_archive,
)
from routerinterp.fidelity.prepare_behavioral_continuation import (
    build_behavioral_continuation_prepare_report,
    validate_archived_prediction_coverage,
    validate_dependencies,
)
from routerinterp.fidelity.reconcile_itr01_r2_spend import (
    build_spend_reconciliation_report,
)
from routerinterp.fidelity.stock_fa2_env_spec import (
    compatible_cuda_devel_environment_spec,
    diagnose_stock_fa2_failure,
)


def test_baseline_constant() -> None:
    assert BASELINE_SHA == "d950d3a4118d145de717311c829a932ac52fc814"


def test_compressed_archive_roundtrip() -> None:
    report = verify_compressed_archive()
    assert report["ok"] is True
    assert report["raw_sha256"] == EXPECTED_RAW_SHA256
    assert report["n_rows"] == 64
    assert report["compression"] == "xz"


def test_path_c_passes_preregistered_vs_fallback() -> None:
    from routerinterp.fidelity.analyze_itr01_r2a import iter_item_rows

    rows = list(iter_item_rows())
    c_report = aggregate_candidate(rows, comparison_key="C_vs_D")
    ruling = path_c_satisfies_preregistered(c_report)
    assert c_report["ok_scientific"] is True
    assert c_report["ok_coverage"] is True
    assert ruling["ruling"] == "PASS"
    assert ruling["thresholds_unchanged"] is True
    assert ruling["comparator"]["automatic_f2_clearance"] is False
    assert ruling["comparator"]["stock_xllm_fa2"] is False
    assert ruling["comparator"]["stock_kernel_equivalence_claimed"] is False


def test_b_vs_d_fails_scientific() -> None:
    from routerinterp.fidelity.analyze_itr01_r2a import iter_item_rows

    rows = list(iter_item_rows())
    b_report = aggregate_candidate(rows, comparison_key="locked_vs_D")
    assert b_report["n_prompts"] == 64
    assert b_report["ok_coverage"] is True
    assert b_report["ok_scientific"] is False
    assert len(b_report["by_routing_site"]["disagreement_rate"]) == 112
    assert set(b_report["by_length_bin"]["disagreement_rate"]) == {
        "16",
        "32",
        "64",
        "128",
        "256",
    }


def test_stock_fa2_diagnosis_identifies_nvcc() -> None:
    diagnosis = diagnose_stock_fa2_failure()
    ids = {c["id"] for c in diagnosis["root_causes"]}
    assert "missing_nvcc" in ids
    assert "cuda_home_unset" in ids
    assert diagnosis["stock_install_succeeded"] is False
    env = compatible_cuda_devel_environment_spec()
    assert env["installation_attempted"] is False
    assert env["fa3_forbidden"] is True
    assert env["compiler_toolkit"]["nvcc_required"] is True
    assert "devel" in env["base_image"]["preferred"]


def test_behavioral_continuation_ready_no_self_sub() -> None:
    deps = validate_dependencies()
    assert deps["ok"] is True
    assert deps["results"]["pyarrow"] is True
    coverage = validate_archived_prediction_coverage()
    assert coverage["ok"] is True
    assert coverage["self_substitution_forbidden"] is True
    assert coverage["n_hellaswag_missing"] == 0
    report = build_behavioral_continuation_prepare_report()
    assert report["ok"] is True
    assert report["launch_authorized"] is False


def test_behavioral_scoring_rejects_missing_archive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import routerinterp.fidelity.behavioral_scoring as bs

    monkeypatch.setattr(bs, "_load_archived_pred_map", lambda _p: {})
    with pytest.raises(RuntimeError, match="self-substitution is forbidden"):
        # Tiny fixture path: use CPU tiny model only if we get past archive check.
        # Empty archive map should fail on first HS item before model use.
        class _Dummy:
            def __call__(self, *a, **k):
                raise AssertionError("model should not be called")

        bs.run_behavioral_subset_scoring(
            _Dummy(),
            device=__import__("torch").device("cpu"),
            max_items=2,
        )


def test_spend_and_termination_reconciliation() -> None:
    report = build_spend_reconciliation_report()
    ledger = report["ledger_reconciliation"]
    assert ledger["ledger_source"] in {
        "committed_snapshot",
        "live_results_ledger",
    }
    assert ledger["stock_fa2"]["consumed"] is True
    assert ledger["differential"]["consumed"] is True
    assert ledger["stock_fa2"]["within_ceiling"] is True
    assert ledger["differential"]["within_ceiling"] is True
    assert report["termination"]["stock_fa2"]["termination_verification"]["ok"] is True
    assert report["ok"] is True


def test_xz_archive_file_present() -> None:
    path = Path("execution_records/itr01_r2_a/item_results.jsonl.xz")
    assert path.is_file()
    with lzma.open(path, "rt", encoding="utf-8") as handle:
        n = sum(1 for line in handle if line.strip())
    assert n == 64
