"""IPR-03-R1 prep tests ($0)."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.ipr03_r1.analysis_cpu import (
    apply_claim_narrowing,
    prepare_contrast_plan,
    run_cpu_prep_smoke,
)
from routerinterp.representations.ipr03_r1.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_r1.engineering_gates import (
    run_engineering_prep_smoke,
    simulate_realized_perturbation,
)
from routerinterp.representations.ipr03_r1.execute_prep import run_ipr03_r1_prep
from routerinterp.representations.ipr03_r1.fn2_lock import (
    assert_fn2_lock_intact,
    build_fn2_lock,
    write_fn2_lock,
)
from routerinterp.representations.ipr03_r1.spec import (
    BASELINE,
    GPU_ENGINEERING_AUTHORIZED,
    MISSING_CONTRASTS,
    N_LEXICAL_CONTROL_DIRECTIONS,
    PAID_EXECUTION_AUTHORIZED,
    TOKEN_POLICY,
)
from routerinterp.representations.t012.execute_modal import (
    archive_monitor_failure,
    monitor_until_termination,
)


def test_auth_off_and_baseline() -> None:
    assert BASELINE.startswith("afc8170")
    assert PAID_EXECUTION_AUTHORIZED is False
    assert GPU_ENGINEERING_AUTHORIZED is False
    assert refuse_paid_execution()["refused"] is True
    assert TOKEN_POLICY == "last_story_token"
    assert len(MISSING_CONTRASTS) == 9


def test_fn2_lock_hash_enforcement(tmp_path: Path) -> None:
    path = tmp_path / "fn2_lock.json"
    lock = build_fn2_lock(lexical_ensemble_sha256="a" * 64)
    write_fn2_lock(path, lock)
    assert assert_fn2_lock_intact(path)["ok"] is True
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("last_story_token", "all_tokens_tampered"),
        encoding="utf-8",
    )
    with pytest.raises(Exception):
        assert_fn2_lock_intact(path)


def test_cpu_and_engineering_smoke() -> None:
    cpu = run_cpu_prep_smoke(seed=0)
    assert cpu["ok"] is True
    assert cpu["paid_refused"] is True
    assert cpu["lexical_controls"]["n"] >= N_LEXICAL_CONTROL_DIRECTIONS
    assert cpu["smoke"]["probe_exceeds_tfidf_ci"] in (True, False)
    assert "residualized_direction" in cpu["smoke"]
    plan = prepare_contrast_plan()
    assert len(plan["missing_contrasts"]) == 9
    eng = run_engineering_prep_smoke(dim=32, seed=2)
    assert eng["ok"] is True
    assert eng["p2f1"]["not_t013_science"] is True
    assert eng["natural_value_patching"]["id"].startswith("F11")


def test_claim_narrowing_mechanical() -> None:
    out = apply_claim_narrowing(
        residualized_results={
            "relaxation_versus_calmness": {
                "meets_ac12_ci_rule": False,
                "permutation_p": 1.0,
            },
            "desperation_versus_frustration": {
                "meets_ac12_ci_rule": False,
                "permutation_p": 1.0,
            },
            "desperation_versus_anxiety": {
                "meets_ac12_ci_rule": False,
                "permutation_p": 1.0,
            },
        }
    )
    assert "low-arousal positive affect" in out["relaxation_claim_label"]
    assert out["residualization_alone_does_not_establish_affect_specificity"] is True


def test_monitor_archives_function_timeout(tmp_path: Path) -> None:
    class FunctionTimeoutError(Exception):
        """Stand-in for modal.exception.FunctionTimeoutError."""

    def poll(_fc: str, timeout_seconds: float = 30.0) -> dict:
        raise FunctionTimeoutError("injected timeout 7200s")

    def stop(app_id: str) -> dict:
        return {"ok": True, "verified": True, "app_id": app_id, "state": "STOPPED"}

    result = monitor_until_termination(
        app_id="ap-test",
        function_call_id="fc-test",
        projected_envelope_usd=3.0,
        already_spent_usd=0.0,
        watchdog_seconds=60.0,
        poll_fn=poll,
        stop_fn=stop,
        failure_dir=tmp_path / "fail",
    )
    assert result["ok"] is False
    assert result["error"]["type"] == "FunctionTimeoutError"
    assert (tmp_path / "fail" / "monitor_failure.json").is_file()
    archived = archive_monitor_failure(
        app_id="ap-x",
        function_call_id="fc-x",
        error=FunctionTimeoutError("direct"),
        failure_dir=tmp_path / "direct",
    )
    assert archived["ok"] is False


def test_realized_perturbation_thresholds() -> None:
    import numpy as np

    direction = np.ones(16) / np.sqrt(16)
    large = simulate_realized_perturbation(direction * 2.0, bf16_quantize=True)
    assert "realized_over_requested" in large
    assert large["thresholds"]["directional_cosine_min"] == 0.95


def test_prep_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import routerinterp.representations.ipr03_r1.execute_prep as prep

    monkeypatch.setattr(prep, "evidence_dir", lambda _root=None: tmp_path / "ipr_03_r1")
    # Avoid mutating live ledger in unit test
    import routerinterp.representations.ipr03_r1.records as records

    monkeypatch.setattr(
        records,
        "ensure_t012_b_ledger_entry",
        lambda: {"ok": True, "written": False, "already_present": True},
    )
    summary = run_ipr03_r1_prep(root=repo_root())
    assert summary["ok"] is True
    assert summary["prep_spend_usd"] == 0.0
    assert summary["ipr03_cleared"] is False
    assert (tmp_path / "ipr_03_r1" / "fn2_lock.json").is_file()
    assert (tmp_path / "ipr_03_r1" / "FINDING_MATRIX.json").is_file()


def test_ipr03_md_section_a_present() -> None:
    path = repo_root() / "reviews" / "IPR-03.md"
    text = path.read_text(encoding="utf-8")
    assert "## Section A — External reviewer" in text
    assert "APPROVE WITH CONDITIONS" in text
    assert "afc817063b867b93dead2c6c1bab06653cf004c0" in text
