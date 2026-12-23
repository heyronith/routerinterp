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
from routerinterp.representations.ipr03_integration.fixtures import (
    complete_engineering_result,
)
from routerinterp.representations.ipr03_integration.inference import (
    classify_comparison,
    family_magnitude_inference,
    magnitude_inference,
)
from routerinterp.representations.ipr03_integration.mock_backend import (
    CampaignMockBackend,
)
from routerinterp.representations.ipr03_integration.orchestrator import (
    execute_campaign,
    production_launcher,
)
from routerinterp.representations.ipr03_integration.pins import (
    load_methodology_amendment_expected_sha256,
)
from routerinterp.representations.ipr03_integration.settlement import (
    measured_billing_usd,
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
from routerinterp.representations.ipr03_r2.fn2_ops import body_digest
from routerinterp.representations.ipr03_r5.campaign import (
    invocation_reservation,
    reserve_invocation,
    stage_limits,
)
from routerinterp.representations.ipr03_r5.canonical_directions import (
    verify_canonical_directions,
)

ROOT = Path(__file__).resolve().parents[1]


def _authorize_mocked_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_r2.authorization.PAID_EXECUTION_AUTHORIZED",
        True,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_r2.authorization.GPU_ENGINEERING_AUTHORIZED",
        True,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_r5.reextraction.ROUTING_REEXTRACTION_AUTHORIZED",
        True,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_integration.authorization.REMAINING_CAMPAIGN_AUTHORIZED",
        True,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_integration.authorization.REMAINING_CAMPAIGN_PAID_EXECUTION_AUTHORIZED",
        True,
    )
    monkeypatch.setattr(
        "routerinterp.representations.ipr03_integration.authorization.OWNER_LAUNCH_AUTHORIZATION_RECORDED",
        True,
    )
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv("IPR03_R4_GPU_ENGINEERING_EXECUTE", "1")
    monkeypatch.setenv("ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE", "1")


def _project_ledger(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results" / "budget_ledger.json"
    if source.is_file():
        ledger = json.loads(source.read_text(encoding="utf-8"))
    else:
        ledger = {"reserved": {}, "consumed": {}}
    for bucket in ("reserved", "consumed"):
        rows = dict(ledger.get(bucket) or {})
        ledger[bucket] = {
            key: value
            for key, value in rows.items()
            if not str(key).startswith("IPR-03-integration")
        }
    ledger["reserved_usd"] = float(sum(ledger["reserved"].values()))
    ledger["consumed_usd"] = float(sum(ledger["consumed"].values()))
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return path


def _run_production_campaign(
    state_dir: Path,
    backend: CampaignMockBackend,
    **kwargs: object,
) -> dict:
    ledger = _project_ledger(state_dir / "project_ledger.json")
    return execute_campaign(
        state_dir,
        launcher=production_launcher,
        backend=backend,
        lifecycle_root=state_dir / "lifecycle",
        ledger_dir=state_dir / "ledgers",
        project_ledger=ledger,
        **kwargs,
    )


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
        assert limits[stage]["ceiling_usd"] == pytest.approx(
            block["recovery_ceiling_usd"]
        )
    assert budget["paid_execution_authorized"] is False
    assert budget["cumulative_ceiling_usd"] == pytest.approx(
        budget["stages"]["routing_reextraction"]["ceiling_usd"]
        + budget["stages"]["gpu_engineering_validation"]["ceiling_usd"]
    )
    assert budget["recovery_cumulative_ceiling_usd"] <= 10.0
    assert budget["stages"]["routing_reextraction"]["recovery_ceiling_usd"] == (
        pytest.approx(4.07)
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


def test_live_campaign_entry_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("IPR03_R4_PAID_EXECUTE", raising=False)
    monkeypatch.delenv("IPR03_R4_GPU_ENGINEERING_EXECUTE", raising=False)
    monkeypatch.delenv("ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE", raising=False)
    with pytest.raises(PreflightError):
        execute_campaign(tmp_path / "live")
    from modal_jobs.ipr03_r5_stages import launch_stage

    with pytest.raises(PreflightError):
        launch_stage(
            "routing_reextraction",
            run_id="IPR-03-integration-live",
            campaign_id="IPR-03-integration",
            payload={"record_ids": ["x"]},
            reservation_usd=0.1,
        )


def test_owner_authorization_is_recorded_for_remaining_campaign() -> None:
    from routerinterp.representations.ipr03_integration import authorization as auth

    assert auth.OWNER_LAUNCH_AUTHORIZATION_RECORDED is True
    assert auth.REMAINING_CAMPAIGN_AUTHORIZED is True
    assert auth.REMAINING_CAMPAIGN_PAID_EXECUTION_AUTHORIZED is False
    assert auth.AUTHORIZED_ADDITIONAL_EXPENDITURE_USD == 10.0
    record = json.loads(
        (
            ROOT
            / "execution_records/ipr_03_integration/production/prelaunch/"
            / "owner_authorization.json"
        ).read_text()
    )
    assert record["authorized_by"] == "owner"
    assert record["authorized_additional_expenditure_usd"] == 10.0
    assert record["principal_scientist_prelaunch_review"] == "passed"
    assert (
        record["reviewed_implementation_commit"]
        == "0a929b35a6a69b1ea4d409d588bf16ba8b2cb6c8"
    )


def test_amendment_pin_is_independent_of_self_reported_hash() -> None:
    amendment = json.loads(
        (
            ROOT / "execution_records/ipr_03_prelaunch/methodology_lock_amendment.json"
        ).read_text(encoding="utf-8")
    )
    pin = load_methodology_amendment_expected_sha256()
    assert pin == body_digest(amendment)
    locks = enforce_t013_locks(ROOT)
    assert locks["amendment_lock_sha256"] == pin


def test_missing_billing_is_not_zero() -> None:
    with pytest.raises(PreflightError, match="missing"):
        measured_billing_usd({"measured_usd": None})
    with pytest.raises(PreflightError, match="missing"):
        measured_billing_usd({})


def test_production_campaign_uses_launcher_lifecycle_and_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _authorize_mocked_production(monkeypatch)
    success_dir = tmp_path / "success"
    backend = CampaignMockBackend(success_dir / "volume")
    state = _run_production_campaign(success_dir, backend)
    assert state["status"] == "complete"
    assert all(row["status"] == "complete" for row in state["stages"].values())
    assert backend.contacted_modal is False
    assert backend.spawn_count == 3
    gpu_payload = next(
        item for item in backend.payloads if "doses" in item
    )
    assert isinstance(gpu_payload["chunk_plan"], list)
    assert gpu_payload["n_controls"] == 32
    re_payload = next(item for item in backend.payloads if "record_ids" in item)
    assert len(re_payload["record_ids"]) == 600
    natural = json.loads(
        (
            success_dir
            / "integrated_routing_and_natural_contrasts"
            / "natural_contrasts.json"
        ).read_text(encoding="utf-8")
    )
    assert natural["n_contrasts"] == 6
    assert natural["matching_metadata_substituted"] is False
    for row in natural["contrasts"].values():
        assert row["signed_routing_difference"] is not None
        assert row["length_sensitivity"]["ok"] is True
        assert "matching_attrition" in row
        assert "overlap" in row
    gate = json.loads(
        (
            success_dir / "pretrained_p2_engineering_validation" / "gate.json"
        ).read_text(encoding="utf-8")
    )
    assert gate["scientific_gates_passed"] is True
    assert gate["partial_chunk_accepted_as_final"] is False
    project = json.loads((success_dir / "project_ledger.json").read_text())
    assert "IPR-03-integration-reextract_0000" in project["consumed"]
    assert project["consumed"]["IPR-03-integration-reextract_0000"] == pytest.approx(
        0.02
    )
    stage_ledger = json.loads(
        (success_dir / "ledgers" / "routing_reextraction.json").read_text()
    )
    settled = stage_ledger["campaigns"]["IPR-03-integration"]["invocations"][
        "IPR-03-integration-reextract_0000"
    ]
    assert settled["status"] == "settled"
    assert float(settled["settled_usd"]) == pytest.approx(0.02)

    interrupted = tmp_path / "interrupted"
    first_backend = CampaignMockBackend(
        interrupted / "volume", interrupt_before_poll=True
    )
    with pytest.raises(PreflightError, match="lifecycle failed during monitoring"):
        _run_production_campaign(interrupted, first_backend)
    assert first_backend.spawn_count == 1
    first_backend.interrupt_before_poll = False
    finished = _run_production_campaign(interrupted, first_backend)
    assert finished["status"] == "complete"
    assert first_backend.spawn_count == 3

    exhausted = tmp_path / "budget"
    exhausted.mkdir()
    limits = integration_stage_limits()["routing_reextraction"]
    timeout_cost = float(limits["timeout_seconds"]) / 3600.0 * float(
        limits["hourly_usd"]
    )
    reserve_invocation(
        "routing_reextraction",
        campaign_id="IPR-03-integration",
        invocation_id="IPR-03-integration-prior",
        reservation_usd=timeout_cost,
        ledger_dir=exhausted / "ledgers",
        ceiling_usd=float(limits["ceiling_usd"]),
        limits=limits,
    )
    reserve_invocation(
        "routing_reextraction",
        campaign_id="IPR-03-integration",
        invocation_id="IPR-03-integration-prior-hold",
        reservation_usd=timeout_cost,
        ledger_dir=exhausted / "ledgers",
        ceiling_usd=float(limits["ceiling_usd"]),
        limits=limits,
    )
    reserve_invocation(
        "routing_reextraction",
        campaign_id="IPR-03-integration",
        invocation_id="IPR-03-integration-prior-hold-2",
        reservation_usd=timeout_cost,
        ledger_dir=exhausted / "ledgers",
        ceiling_usd=float(limits["ceiling_usd"]),
        limits=limits,
    )
    with pytest.raises(PreflightError):
        _run_production_campaign(
            exhausted, CampaignMockBackend(exhausted / "volume")
        )
    assert (exhausted / "failure.json").is_file()
    assert not (exhausted / "integrated_routing_and_natural_contrasts").exists()

    gated = tmp_path / "gates"
    failed = complete_engineering_result()
    failed["p2f1"]["doses"][0]["paired_prompt_comparison"]["ci95"] = [-0.01, 0.02]
    with pytest.raises(
        PreflightError, match="scientific gates failed|P2-F1|lower bound"
    ):
        _run_production_campaign(
            gated,
            CampaignMockBackend(gated / "volume", engineering_result=failed),
        )
    assert not (gated / "f1_f4_evidence_assembly" / "summary.json").exists()

    partial = tmp_path / "partial"
    with pytest.raises(PreflightError, match="partial engineering chunks"):
        _run_production_campaign(
            partial,
            CampaignMockBackend(
                partial / "volume", force_incomplete_engineering=True
            ),
        )

    missing_billing = tmp_path / "missing-billing"
    with pytest.raises(PreflightError, match="lifecycle incomplete|billing"):
        _run_production_campaign(
            missing_billing,
            CampaignMockBackend(missing_billing / "volume", measured_usd=None),
        )
    assert not (missing_billing / "project_ledger.json").exists() or (
        "IPR-03-integration-reextract_0000"
        not in json.loads(
            (missing_billing / "project_ledger.json").read_text()
        ).get("consumed", {})
    )

    missing = tmp_path / "missing"
    missing_backend = CampaignMockBackend(missing / "volume")
    _run_production_campaign(missing, missing_backend)
    (missing / "routing_reextraction" / "summary.json").unlink()
    with pytest.raises(PreflightError, match="authenticated output missing"):
        _run_production_campaign(missing, missing_backend)


def test_length_sensitivity_uses_tvd_not_cancelling_signed_mean() -> None:
    from routerinterp.representations.ipr03_integration.natural import (
        _pair_routing_scalars,
        pair_routing_tvd,
    )

    signed = [0.4, -0.4, 0.1, -0.1]
    assert abs(float(np.mean(signed))) < 1e-12
    assert pair_routing_tvd(signed) == 0.5
    window = [
        [0.4, -0.4, 0.0],
        [0.2, -0.2, 0.0],
    ]
    assert pair_routing_tvd(window) == pytest.approx(0.3)
    scalars = _pair_routing_scalars(
        {
            "pairs": [
                {"routing_status": "paired", "signed_difference": signed},
            ]
        }
    )
    assert scalars == [0.5]


def test_proposed_dose_amendment_keeps_thresholds_and_three_doses() -> None:
    from routerinterp.representations.ipr03_integration.failure_analysis import (
        propose_dose_amendment,
    )

    amendment = propose_dose_amendment(
        {"empirical_all_prompt_floor_l2": 0.58},
        {
            "mapping": {
                "desperation_versus_other_affect": {
                    "reliable_l2_as_natural_sd": {"0.58": 0.05}
                }
            }
        },
    )
    assert amendment["status"] == "proposed_pending_scientific_review"
    assert amendment["supersedes_production_lock"] is False
    assert amendment["thresholds_retained"]["directional_cosine_min"] == 0.95
    assert amendment["thresholds_retained"]["realized_over_requested_min"] == 0.95
    assert amendment["proposed_grid"] == [0.6, 1.125, 2.0]
    assert amendment["natural_sd_mapping_not_used_for_selection"] is True
    assert amendment["paid_execution_authorized"] is False
