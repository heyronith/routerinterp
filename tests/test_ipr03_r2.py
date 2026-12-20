"""IPR-03-R2 production implementation tests ($0; mocked Modal)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.authorization import refuse_paid_execution
from routerinterp.representations.ipr03_r2.bf16_realization import (
    match_controls_on_realized_norm,
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.cost_model import resource_envelopes_derived
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    run_engineering_production_smoke,
)
from routerinterp.representations.ipr03_r2.execute_prep import run_ipr03_r2_prep
from routerinterp.representations.ipr03_r2.fn2_ops import (
    apply_decision_table,
    enforce_fn2_lock,
    natural_contrast_matching,
)
from routerinterp.representations.ipr03_r2.nine_contrast import (
    synthetic_nine_contrast_smoke,
)
from routerinterp.representations.ipr03_r2.residual_direction import (
    map_standardized_to_activation_space,
    nested_residualized_direction,
    validate_deployable_direction,
)
from routerinterp.representations.ipr03_r2.spec import (
    BASELINE,
    MISSING_CONTRASTS,
    PAID_EXECUTION_AUTHORIZED,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)
from routerinterp.representations.t011_r1.linear import standardize_fit


def test_auth_off_baseline() -> None:
    assert BASELINE.startswith("f57c5cd")
    assert PAID_EXECUTION_AUTHORIZED is False
    assert refuse_paid_execution()["refused"] is True
    assert len(MISSING_CONTRASTS) == 9


def test_residual_maps_to_activation_space() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    n, dim = 60, 24
    features = rng.normal(size=(n, dim))
    labels = np.asarray([i % 2 for i in range(n)], dtype=np.int64)
    features[labels == 1] += 0.6
    topics = [f"t{i % 6}" for i in range(n)]
    # Lexical content must NOT perfectly encode labels (else residualization
    # correctly zeroes the direction). Keep weak shared vocabulary.
    texts = [f"shared narrative token alpha beta {i % 3} gamma " * 4 for i in range(n)]
    out = nested_residualized_direction(
        features=features,
        labels=labels,
        topics=topics,
        texts=texts,
        n_bootstrap=32,
    )
    assert out["maps_standardized_to_activation_space"] is True
    assert out["distinguishes_readout_from_steering"] is True
    assert len(out["steering_vector"]) == dim
    assert abs(np.linalg.norm(out["steering_vector"]) - 1.0) < 1e-6
    # mapping validation on a fold-like residual
    resid = features
    mean, scale = standardize_fit(resid)
    readout = np.asarray(out["readout_coefficients"], dtype=np.float64)
    steering = map_standardized_to_activation_space(readout, scale)
    val = validate_deployable_direction(
        resid_features=resid, mean=mean, scale=scale, readout=readout, steering=steering
    )
    assert val["ok"] is True


def test_nine_contrast_smoke() -> None:
    out = synthetic_nine_contrast_smoke(seed=1, n_permutations=0)
    assert out["ok"] is True
    assert len(out["contrasts"]) >= 9
    for c in MISSING_CONTRASTS:
        assert c in out["contrasts"]
        assert "0" in out["contrasts"][c]
    assert "claim_narrowing" in out
    assert out["f9_lexical_specificity"] == "not_met"


def test_bf16_realized_definition() -> None:
    rng = np.random.Generator(np.random.PCG64(2))
    original = rng.normal(size=32)
    direction = rng.normal(size=32)
    direction /= np.linalg.norm(direction)
    meas = realized_bf16_perturbation(original, direction * 2.0)
    assert meas["definition"] == "modified_bf16_state_minus_original_bf16_state"
    assert "realized_over_requested" in meas
    assert meas["thresholds"]["directional_cosine_min"] == REALIZED_COSINE_MIN
    assert meas["thresholds"]["realized_over_requested_min"] == REALIZED_NORM_RATIO_MIN
    controls = [rng.normal(size=32) for _ in range(4)]
    matched = match_controls_on_realized_norm(
        float(meas["realized_norm"]), controls, original_state=original
    )
    assert matched["ok"] is True


def test_engineering_smoke_p2() -> None:
    out = run_engineering_production_smoke(seed=3)
    assert out["ok"] is True
    assert out["p2f1"]["not_t013_science"] is True
    assert out["p2f2"]["gate"] == "P2-F2"
    assert out["p2f1"]["match_controls_on"] == "realized_norm"


def test_fn2_matching_and_decision() -> None:
    records = []
    for topic in ("a", "b"):
        for cat in ("desperation", "anxiety"):
            for i in range(3):
                records.append(
                    {
                        "research_category": cat,
                        "topic": topic,
                        "raw_text": f"{cat} body tok{i % 2}",
                    }
                )
    m = natural_contrast_matching(
        records, positive_category="desperation", negative_category="anxiety"
    )
    assert m["n_matched_pairs"] >= 1
    assert "matching_attrition" in m
    d = apply_decision_table(
        magnitude_outcome="within_equivalence_of_random_null",
        pattern_outcome="any",
    )
    assert d["decision"] == "contradicted"


def test_fn2_lock_enforcement(tmp_path: Path) -> None:
    from routerinterp.representations.ipr03_r1.fn2_lock import (
        build_fn2_lock,
        write_fn2_lock,
    )

    path = tmp_path / "fn2.json"
    write_fn2_lock(path, build_fn2_lock())
    assert enforce_fn2_lock(path)["ok"] is True
    path.write_text(
        path.read_text().replace("last_story_token", "tampered"),
        encoding="utf-8",
    )
    with pytest.raises(PreflightError):
        enforce_fn2_lock(path)


def test_cost_model_not_fixed_43() -> None:
    env = resource_envelopes_derived()
    assert env["fixed_43_usd_not_assumed"] is True
    assert env["paid_execution_authorized"] is False
    assert "cpu_detail" in env
    # Must be derived from ops — not hard-coded 25+3+15=43
    assert env["total_derived_usd"] != 43.0 or (
        env["cpu_detail"]["projected_usd"] != 25.0
    )


def test_launchers_refuse_when_unauthorized() -> None:
    from modal_jobs.ipr03_r2_cpu_analysis import launch_detached_cpu_analysis
    from modal_jobs.ipr03_r2_gpu_engineering import launch_detached_gpu_engineering

    with pytest.raises(PreflightError):
        launch_detached_cpu_analysis({})
    with pytest.raises(PreflightError):
        launch_detached_gpu_engineering({})


def test_authorized_cpu_launcher_not_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When authorized, launch path spawns a real worker — no placeholder exception."""
    import modal_jobs.ipr03_r2_cpu_analysis as cpu_mod

    import routerinterp.representations.ipr03_r2.authorization as auth
    import routerinterp.representations.ipr03_r2.spec as spec

    monkeypatch.setattr(spec, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(spec, "CPU_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setattr(auth, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "CPU_ANALYSIS_AUTHORIZED", True)

    fake_modal = MagicMock()
    fake_app = MagicMock()
    fake_app.app_id = "ap-test-ipr03-r2"
    fake_volume = MagicMock()
    fake_call = MagicMock()
    fake_call.object_id = "fc-test-ipr03-r2"
    orchestrator = MagicMock()
    orchestrator.spawn.return_value = fake_call

    monkeypatch.setattr(cpu_mod, "modal", fake_modal)
    monkeypatch.setattr(
        cpu_mod,
        "get_cpu_runtime",
        lambda: {"app": fake_app, "orchestrator": orchestrator, "volume": fake_volume},
    )
    monkeypatch.setattr(
        cpu_mod,
        "open_detached_app_context",
        lambda app: "ap-test-ipr03-r2",
    )
    monkeypatch.setattr(cpu_mod, "close_detached_app_context", lambda: None)

    result = cpu_mod.launch_detached_cpu_analysis({"output_dir": "/tmp/x"})
    assert result["ok"] is True
    assert result["placeholder"] is False
    assert result["function_call_id"] == "fc-test-ipr03-r2"
    orchestrator.spawn.assert_called_once()


def test_authorized_gpu_launcher_not_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import modal_jobs.ipr03_r2_gpu_engineering as gpu_mod

    import routerinterp.representations.ipr03_r2.authorization as auth
    import routerinterp.representations.ipr03_r2.spec as spec

    monkeypatch.setattr(spec, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(spec, "GPU_ENGINEERING_AUTHORIZED", True)
    monkeypatch.setattr(auth, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "GPU_ENGINEERING_AUTHORIZED", True)

    fake_app = MagicMock()
    fake_volume = MagicMock()
    fake_call = MagicMock()
    fake_call.object_id = "fc-gpu"
    orchestrator = MagicMock()
    orchestrator.spawn.return_value = fake_call
    monkeypatch.setattr(gpu_mod, "modal", MagicMock())
    monkeypatch.setattr(
        gpu_mod,
        "get_gpu_runtime",
        lambda: {"app": fake_app, "orchestrator": orchestrator, "volume": fake_volume},
    )
    monkeypatch.setattr(gpu_mod, "open_detached_app_context", lambda app: "ap-gpu")
    monkeypatch.setattr(gpu_mod, "close_detached_app_context", lambda: None)
    result = gpu_mod.launch_detached_gpu_engineering({"seed": 0})
    assert result["placeholder"] is False
    assert result["not_t013_science"] is True
    orchestrator.spawn.assert_called_once()


def test_cpu_worker_archives_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.representations.ipr03_r2 import cpu_worker

    monkeypatch.setattr(cpu_worker, "cpu_analysis_permitted", lambda: True)
    with pytest.raises(PreflightError):
        cpu_worker.cpu_analysis_worker({"output_dir": str(tmp_path / "out")})
    assert (tmp_path / "out" / "failures" / "worker_failure.json").is_file()


def test_gpu_worker_synthetic_authorized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.representations.ipr03_r2 import gpu_worker

    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    out = gpu_worker.gpu_engineering_worker(
        {"output_dir": str(tmp_path / "gout"), "use_pretrained": False, "seed": 0}
    )
    assert out["ok"] is True
    assert out["result"]["mode"] == "synthetic_authorized_worker"


def test_r1_authorized_delegates_without_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import modal_jobs.ipr03_r1_cpu_analysis as r1

    monkeypatch.setattr(r1, "CPU_ANALYSIS_AUTHORIZED", True)
    called: dict[str, Any] = {}

    def fake_launch(payload: dict[str, Any]) -> dict[str, Any]:
        called["payload"] = payload
        return {"ok": True, "placeholder": False, "delegated": True}

    # Patch wherever the name is bound after import resolution
    import modal_jobs.ipr03_r2_cpu_analysis as r2

    monkeypatch.setattr(r2, "launch_detached_cpu_analysis", fake_launch)
    out = r1.launch_detached_cpu_analysis({"x": 1})
    assert out["placeholder"] is False
    assert called["payload"]["x"] == 1


def test_prep_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import routerinterp.representations.ipr03_r2.execute_prep as prep

    monkeypatch.setattr(prep, "evidence_dir", lambda _root=None: tmp_path / "ipr_03_r2")
    monkeypatch.setattr(prep, "require_verified_git_sha", lambda _root: "deadbeef" * 5)
    summary = run_ipr03_r2_prep(root=repo_root())
    assert summary["ok"] is True
    assert summary["prep_spend_usd"] == 0.0
    assert summary["ipr03_cleared"] is False
    assert (tmp_path / "ipr_03_r2" / "FINDING_MATRIX.json").is_file()
    assert (tmp_path / "ipr_03_r2" / "adversarial_launch_rejection.json").is_file()
