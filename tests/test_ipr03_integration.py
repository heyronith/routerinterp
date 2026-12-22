"""IPR-03 production-integration tests. Mocked remote execution only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_integration.budget import (
    integration_budget,
    integration_stage_limits,
)
from routerinterp.representations.ipr03_integration.inference import (
    classify_comparison,
    family_magnitude_inference,
    magnitude_inference,
)
from routerinterp.representations.ipr03_integration.mock_launcher import (
    MockRemoteLauncher,
)
from routerinterp.representations.ipr03_integration.orchestrator import (
    execute_campaign,
)
from routerinterp.representations.ipr03_integration.t013_analysis import (
    enforce_t013_locks,
    refuse_t013_execution,
    run_t013_analysis,
)
from routerinterp.representations.ipr03_integration.workload import (
    engineering_unit_ids,
    workload_assessment,
)
from routerinterp.representations.ipr03_prelaunch.spec import NATURAL_SD_STRENGTH_GRID
from routerinterp.representations.ipr03_r5.campaign import (
    invocation_reservation,
    stage_limits,
)
from routerinterp.representations.ipr03_r5.canonical_directions import (
    verify_canonical_directions,
)

ROOT = Path(__file__).resolve().parents[1]


def _topics(n: int = 12) -> list[str]:
    return [f"t{i}" for i in range(n) for _ in range(2)]


def _ensembles() -> dict[str, dict[str, int]]:
    return {
        "isotropic": {"n_directions": 32},
        "covariance_shaped_discovery_only": {"n_directions": 32},
        "non_affective_semantic": {"n_directions": 32},
        "lexical_control_desperation": {"n_directions": 32},
        "lexical_control_relaxation": {"n_directions": 32},
    }


def _matches() -> list[dict[str, float | bool]]:
    return [
        {
            "treatment_realized_norm": 1.0,
            "control_realized_norm": 1.01,
            "matched_on_realized_norm": True,
        }
    ]


def _controls(values: list[float]) -> dict[str, list[float]]:
    return {
        "isotropic": list(values),
        "covariance_shaped_discovery_only": list(values),
        "non_affective_semantic": list(values),
        "lexical_control_desperation": list(values),
        "lexical_control_relaxation": list(values),
    }


def _strength_block(affect: list[float], control: list[float]) -> dict[str, object]:
    return {
        "affect_prompt_tvd": affect,
        "control_prompt_tvd": _controls(control),
        "topics": _topics(),
        "ensembles": _ensembles(),
        "realized_matches": _matches(),
    }


def _pattern_payload() -> dict[str, object]:
    shifts = {f"t{i}": np.array([1.0, 0.0, 0.0, 0.0]) for i in range(12)}
    disc = {f"t{i}": np.array([0.0, 1.0, 0.0, 0.0]) for i in range(12)}
    randoms = [
        {f"t{i}": np.array([0.0, 0.0, 1.0, 0.0]) for i in range(12)}
        for _ in range(32)
    ]
    return {
        "affect_topic_shifts": shifts,
        "discriminant_topic_shifts": disc,
        "random_topic_shifts": randoms,
        "natural_target": np.array([1.0, 0.0, 0.0, 0.0]),
    }


def test_canonical_units_and_workload_are_worker_compatible() -> None:
    verified = verify_canonical_directions(ROOT)
    assert verified["manifest_sha256"].startswith("421c4aba")
    claims = json.loads(
        (ROOT / "execution_records/ipr_03_prelaunch/claim_report.json").read_text()
    )
    assert claims["n_statistical_units"] == 105
    assessment = workload_assessment()
    assert assessment["ok"] is True
    assert assessment["outstanding_benchmark_required"] is False
    re_ids = assessment["reextraction"]["record_ids"]
    assert len(re_ids) == 600
    assert len(set(re_ids)) == 600
    assert all(not item.startswith("record_") for item in re_ids)
    units = engineering_unit_ids()
    assert units == [
        f"dose_{dose}_prompt_{prompt}" for dose in range(3) for prompt in range(8)
    ]
    assert assessment["engineering"]["packs_per_unit"] == 33
    assert assessment["engineering"]["forwards_per_unit"] == 132
    covered = [
        unit
        for chunk in assessment["engineering"]["chunk_plan"]["chunks"]
        for unit in chunk["unit_ids"]
    ]
    assert sorted(covered) == sorted(units)
    assert assessment["payload_compatibility"]["ok"] is True
    for chunk in assessment["reextraction"]["chunk_plan"]["chunks"]:
        assert chunk["projected_seconds"] <= 950
    for chunk in assessment["engineering"]["chunk_plan"]["chunks"]:
        assert chunk["projected_seconds"] <= 1800


def test_integration_ceilings_cover_timeout_reservations() -> None:
    historical = stage_limits()
    assert historical["routing_reextraction"]["ceiling_usd"] == 1.39
    budget = integration_budget()
    limits = integration_stage_limits()
    for stage in ("routing_reextraction", "gpu_engineering_validation"):
        block = budget["stages"][stage]
        timeout_cost = float(block["timeout_cost_usd"])
        assert block["ceiling_usd"] + 1e-12 >= block["n_invocations"] * timeout_cost
        reserved = invocation_reservation(stage, timeout_cost, limits=limits[stage])
        assert reserved == pytest.approx(timeout_cost)
    assert budget["paid_execution_authorized"] is False
    assert budget["cumulative_ceiling_usd"] == pytest.approx(
        budget["stages"]["routing_reextraction"]["ceiling_usd"]
        + budget["stages"]["gpu_engineering_validation"]["ceiling_usd"]
    )


def test_null_inference_holm_family_and_nonoverlapping_rules() -> None:
    topics = _topics()
    far = magnitude_inference(
        affect_prompt_tvd=[0.10] * 24,
        control_prompt_tvd=_controls([0.01] * 24),
        topics=topics,
        n_resamples=200,
        seed=1,
        ensembles=_ensembles(),
        realized_matches=_matches(),
    )
    assert far["ok"] is True
    assert far["comparisons"]["isotropic"]["p_method"] == "exact_paired_topic_signflip"
    close = magnitude_inference(
        affect_prompt_tvd=[0.095] * 24,
        control_prompt_tvd=_controls([0.095] * 24),
        topics=topics,
        n_resamples=200,
        seed=1,
        ensembles=_ensembles(),
        realized_matches=_matches(),
    )
    assert close["equivalent_to_random_null"] is True
    overlap = classify_comparison(
        {
            "ok": True,
            "equivalent": False,
            "ci95_low": 0.03,
        },
        holm_rejected=True,
        affect_mean=0.10,
    )
    assert overlap["superior"] is True
    assert overlap["equivalent"] is False
    short = magnitude_inference(
        affect_prompt_tvd=[0.10] * 24,
        control_prompt_tvd=_controls([0.01] * 24),
        topics=topics,
        ensembles={**_ensembles(), "isotropic": {"n_directions": 8}},
        realized_matches=_matches(),
    )
    assert short["status"] == "inconclusive"
    mismatch = magnitude_inference(
        affect_prompt_tvd=[0.10] * 24,
        control_prompt_tvd=_controls([0.01] * 24),
        topics=topics,
        ensembles=_ensembles(),
        realized_matches=[
            {
                "treatment_realized_norm": 1.0,
                "control_realized_norm": 1.4,
                "matched_on_realized_norm": True,
            }
        ],
    )
    assert mismatch["status"] == "inconclusive"
    strengths = {
        str(level): _strength_block([0.095] * 24, [0.095] * 24)
        for level in NATURAL_SD_STRENGTH_GRID
    }
    contradicted = family_magnitude_inference(strengths, n_resamples=200, seed=2)
    assert contradicted["holm"]["family_size"] == 25
    assert contradicted["h1_contradicted"] is True
    mixed = dict(strengths)
    mixed["2.0"] = _strength_block([0.10] * 24, [0.01] * 24)
    partial = family_magnitude_inference(mixed, n_resamples=200, seed=2)
    assert partial["h1_contradicted"] is False
    few = magnitude_inference(
        affect_prompt_tvd=[0.10] * 4,
        control_prompt_tvd=_controls([0.01] * 4),
        topics=["a", "a", "b", "b"],
        ensembles=_ensembles(),
        realized_matches=_matches(),
    )
    assert few["status"] == "inconclusive"


def test_t013_analysis_path_enforces_locks_without_execution() -> None:
    locks = enforce_t013_locks(ROOT)
    assert locks["ok"] is True
    with pytest.raises(PreflightError, match="T013 execution"):
        refuse_t013_execution()
    with pytest.raises(PreflightError, match="T013 execution"):
        run_t013_analysis({"execute_t013": True, "strengths": {}})
    payload = {
        "strengths": {
            str(level): _strength_block([0.10] * 24, [0.01] * 24)
            for level in NATURAL_SD_STRENGTH_GRID
        },
        "decision_strength": "1.0",
        "n_resamples": 80,
        "seed": 3,
        "router_logit_secondary": {
            "treatment_logit_norm": 2.0,
            "control_logit_norms": [2.01, 1.5],
            "treatment_effect": 0.1,
            "control_effects": [0.02, 0.04],
        },
        **_pattern_payload(),
    }
    result = run_t013_analysis(payload, root=ROOT)
    assert result["t013_executed"] is False
    assert result["router_logit_matched_controls"]["role"] == (
        "secondary_geometric_analysis"
    )
    assert result["decision"]["decision"] in {
        "supported",
        "generic_sensitivity",
        "inconclusive",
        "contradicted",
    }


def test_live_campaign_entry_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(PreflightError, match="paid execution is not authorized"):
        execute_campaign(tmp_path / "live")
    refused = json.loads((tmp_path / "live" / "launch_refused.json").read_text())
    assert refused["ok"] is False
    from modal_jobs.ipr03_r5_stages import launch_stage

    with pytest.raises(PreflightError):
        launch_stage(
            "routing_reextraction",
            run_id="IPR-03-integration-live",
            campaign_id="IPR-03-integration",
            payload={"record_ids": ["x"]},
            reservation_usd=0.1,
        )


def test_mocked_campaign_success_resume_and_failures(tmp_path: Path) -> None:
    success_dir = tmp_path / "success"
    launcher = MockRemoteLauncher(success_dir / "ledgers")
    state = execute_campaign(success_dir, launcher=launcher, mock_remote=True)
    assert state["status"] == "complete"
    assert all(row["status"] == "complete" for row in state["stages"].values())
    gpu_payload = next(
        item
        for item in launcher.payloads
        if item["stage"] == "gpu_engineering_validation"
    )
    assert isinstance(gpu_payload["chunk_plan"], list)
    assert gpu_payload["n_controls"] == 32
    re_payload = next(
        item for item in launcher.payloads if item["stage"] == "routing_reextraction"
    )
    assert len(re_payload["record_ids"]) >= 1
    assert re_payload["record_ids"][0] in workload_assessment()["reextraction"][
        "record_ids"
    ]

    interrupted = tmp_path / "interrupted"
    first = MockRemoteLauncher(interrupted / "ledgers")
    assessment = workload_assessment()
    first_chunk = assessment["reextraction"]["chunk_plan"]["chunks"][0]["chunk_id"]
    with pytest.raises(PreflightError, match="interrupted after"):
        execute_campaign(
            interrupted,
            launcher=first,
            mock_remote=True,
            interrupt_after=first_chunk,
        )
    assert (interrupted / "failure.json").is_file()
    resumed = MockRemoteLauncher(interrupted / "ledgers")
    finished = execute_campaign(interrupted, launcher=resumed, mock_remote=True)
    assert finished["status"] == "complete"
    assert first_chunk not in {
        item["assigned_chunk"]
        for item in resumed.payloads
        if item["stage"] == "routing_reextraction"
    }

    exhausted = tmp_path / "budget"
    poor = MockRemoteLauncher(
        exhausted / "ledgers",
        ceiling_override={"routing_reextraction": 0.01},
    )
    with pytest.raises(PreflightError):
        execute_campaign(exhausted, launcher=poor, mock_remote=True)
    assert (exhausted / "failure.json").is_file()
    assert not (exhausted / "integrated_routing_and_natural_contrasts").exists()

    gated = tmp_path / "gates"
    bad_gates = MockRemoteLauncher(gated / "ledgers", gates_passed=False)
    with pytest.raises(PreflightError, match="scientific gates failed"):
        execute_campaign(gated, launcher=bad_gates, mock_remote=True)
    assert not (gated / "f1_f4_evidence_assembly" / "summary.json").exists()

    missing = tmp_path / "missing"
    execute_campaign(
        missing,
        launcher=MockRemoteLauncher(missing / "ledgers"),
        mock_remote=True,
    )
    (missing / "routing_reextraction" / "summary.json").unlink()
    with pytest.raises(PreflightError, match="authenticated output missing"):
        execute_campaign(
            missing,
            launcher=MockRemoteLauncher(missing / "ledgers"),
            mock_remote=True,
        )

    duplicate = MockRemoteLauncher(tmp_path / "dup-ledgers")
    payload = {
        "campaign_id": "IPR-03-integration",
        "assigned_chunk": assessment["reextraction"]["chunk_plan"]["chunks"][0][
            "chunk_id"
        ],
        "chunk_plan": assessment["reextraction"]["chunk_plan"]["chunks"],
        "record_ids": assessment["reextraction"]["chunk_plan"]["chunks"][0]["unit_ids"],
        "resume_authorized": False,
    }
    timeout_cost = integration_budget()["stages"]["routing_reextraction"][
        "timeout_cost_usd"
    ]
    duplicate(
        "routing_reextraction",
        run_id="IPR-03-integration-dup",
        campaign_id="IPR-03-integration",
        payload=payload,
        reservation_usd=float(timeout_cost),
    )
    with pytest.raises(PreflightError, match="duplicate"):
        duplicate(
            "routing_reextraction",
            run_id="IPR-03-integration-dup",
            campaign_id="IPR-03-integration",
            payload=payload,
            reservation_usd=float(timeout_cost),
        )

    monitored = MockRemoteLauncher(
        tmp_path / "monitor-ledgers",
        monitor_error="injected monitor failure",
    )
    with pytest.raises(RuntimeError, match="injected monitor failure"):
        monitored(
            "routing_reextraction",
            run_id="IPR-03-integration-monitor",
            campaign_id="IPR-03-integration",
            payload=payload,
            reservation_usd=float(timeout_cost),
        )
    assert monitored.terminated == ["IPR-03-integration-monitor"]
    ledger = json.loads(
        (tmp_path / "monitor-ledgers" / "routing_reextraction.json").read_text()
    )
    settled = ledger["campaigns"]["IPR-03-integration"]["invocations"][
        "IPR-03-integration-monitor"
    ]
    assert settled["status"] == "settled"
