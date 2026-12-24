"""IPR-03 relative-dose successor preparation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from modal_jobs.ipr03_relative_gpu import packaged_discovery_inputs

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prospective.spec import FROZEN_DOSES
from routerinterp.representations.ipr03_prospective.spec import (
    OUTPUT_DIR as ORIGINAL_OUTPUT_DIR,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    InstrumentedTorchFixture,
)
from routerinterp.representations.ipr03_relative.aggregate import (
    aggregate_evaluation_chunks,
)
from routerinterp.representations.ipr03_relative.authorization import (
    refuse_sealed_test,
    refuse_t013,
    relative_paid_permitted,
    require_evaluation_locked,
    require_relative_authorized,
)
from routerinterp.representations.ipr03_relative.build import run_relative_prep
from routerinterp.representations.ipr03_relative.costs import relative_cost_estimate
from routerinterp.representations.ipr03_relative.doses import (
    authenticate_calibration_median,
    quantify_natural_range_relationship,
)
from routerinterp.representations.ipr03_relative.freeze import (
    freeze_calibrated_direction,
    require_relative_doses,
)
from routerinterp.representations.ipr03_relative.lifecycle import (
    launch_relative_campaign,
)
from routerinterp.representations.ipr03_relative.outcomes import (
    classify_relative_outcome,
)
from routerinterp.representations.ipr03_relative.partitions import (
    load_frozen_partitions,
)
from routerinterp.representations.ipr03_relative.spec import (
    CALIBRATION_MEDIAN_NORM,
    CAMPAIGN_ID,
    FROZEN_DIRECTION_SHA256,
    INDEPENDENT_PRELAUNCH_REVIEW_CLEARED,
    N_ISOTROPIC_CONTROLS,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    RANGE_CONSTRAINT_REVISION_APPROVED,
    RELATIVE_DOSES,
    RELATIVE_EVALUATION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_relative.supervise import (
    supervise_relative_campaign,
)
from routerinterp.representations.ipr03_relative.worker import (
    run_preflight_worker,
    run_relative_worker,
)

ROOT = repo_root()
ORIGINAL_PREP_HASHES = (
    ROOT / "execution_records/ipr_03_prospective_prep/artifact_hashes.json"
)


class _MockBackend:
    contacted_modal = False

    def spawn(self, payload):
        del payload
        return {"app_id": "ap-relative", "function_call_id": "fc-relative"}

    def poll_call(self, function_call_id: str, *, timeout_seconds=None):
        del function_call_id, timeout_seconds
        return {"ok": True, "stage": "relative_dose_positive_control"}

    def volume_get(self, remote: str, dest: Path) -> dict:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "relative_evaluation_executed": True,
                    "t013_started": False,
                    "sealed_test_accessed": False,
                    "p2f2": {"realizations": [{"accepted_dose": True}]},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (dest / "evidence_hashes.json").write_text("{}\n", encoding="utf-8")
        (dest / "monitor.json").write_text('{"status": "complete"}\n', encoding="utf-8")
        ckpt = dest / "checkpoints"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "checkpoint_manifest.json").write_text(
            '{"chunks": []}\n', encoding="utf-8"
        )
        return {"returncode": 0, "remote": remote, "dest": str(dest)}

    def volume_commit(self):
        return {"ok": True, "committed": True}

    def stop_app(self, app_id: str):
        return {
            "ok": True,
            "verified": True,
            "verified_termination": True,
            "app_id": app_id,
        }

    def capture_billing(self, app_id: str):
        return {"measured_usd": 0.12, "app_id": app_id}


def test_paid_execution_and_range_locks_remain_closed() -> None:
    assert PAID_EXECUTION_AUTHORIZED is False
    assert RELATIVE_EVALUATION_AUTHORIZED is False
    assert RANGE_CONSTRAINT_REVISION_APPROVED is False
    assert INDEPENDENT_PRELAUNCH_REVIEW_CLEARED is False
    assert T013_STARTED is False
    assert SEALED_TEST_ACCESSED is False
    assert relative_paid_permitted() is False
    require_evaluation_locked()
    with pytest.raises(PreflightError, match="paid execution is not authorized"):
        require_relative_authorized()
    with pytest.raises(PreflightError, match="T013 remains unauthorized"):
        refuse_t013()
    with pytest.raises(PreflightError, match="sealed-test access remains unauthorized"):
        refuse_sealed_test()
    with pytest.raises(PreflightError, match="revised range constraint"):
        supervise_relative_campaign(root=ROOT)


def test_relative_doses_use_full_precision_median() -> None:
    median = authenticate_calibration_median(ROOT)
    assert median["calibration_median_norm"] == CALIBRATION_MEDIAN_NORM
    assert median["relative_doses"] == list(RELATIVE_DOSES)
    assert median["rounded_percentages_registered"] is False
    assert RELATIVE_DOSES[0] == 0.60 / CALIBRATION_MEDIAN_NORM
    assert RELATIVE_DOSES != (0.00681, 0.01276, 0.02268)
    frozen = freeze_calibrated_direction(ROOT)
    assert frozen["sha256"] == FROZEN_DIRECTION_SHA256
    assert frozen["doses"] == list(RELATIVE_DOSES)
    assert require_relative_doses(RELATIVE_DOSES) == list(RELATIVE_DOSES)
    with pytest.raises(PreflightError, match="relative doses"):
        require_relative_doses(FROZEN_DOSES)


def test_range_relationship_quantified_without_clipping() -> None:
    ranges = quantify_natural_range_relationship(ROOT)
    assert ranges["clipping_applied"] is False
    assert ranges["range_constraint_silently_relaxed"] is False
    assert ranges["launch_blocked_pending_range_constraint_approval"] is True
    highest = ranges["calibration_design_basis"][2]
    assert highest["n_above_natural_cap"] >= 1
    assert ranges["calibration_states_exceed_natural_cap"] is True


def test_partitions_disclose_numerical_exposure_not_outcomes() -> None:
    partitions = load_frozen_partitions(ROOT)
    assert partitions["retain_all_48_evaluation_prompts"] is True
    assert partitions["prior_numerical_state_exposure"] is True
    assert partitions["prior_routing_outcome_exposure"] is False
    assert "distinct from routing-outcome" in partitions["reuse_disclosure"]


def test_itemized_ceiling_is_separate_and_unpooled() -> None:
    cost = relative_cost_estimate()
    assert cost["campaign_id"] == CAMPAIGN_ID
    assert cost["proposed_ceiling_usd"] == 16.00
    assert cost["ceiling_covers_sequential_peak"] is True
    assert cost["original_prospective_spend_not_pooled"] is True
    assert cost["paid_execution_authorized"] is False
    assert cost["n_forward_equivalents"] == 48 * 3 * 33 * 4
    assert cost["preflight"]["n_numerical_perturbations"] == 4752


def test_discovery_inputs_are_packaged() -> None:
    remotes = {item[1] for item in packaged_discovery_inputs()}
    assert any(path.endswith("direction.json") for path in remotes)
    assert any(path.endswith("prompt_partitions.json") for path in remotes)


def _relative_fixture() -> tuple[InstrumentedTorchFixture, list[list[int]]]:
    # Dim-32 fixture states are too small for the registered relative doses.
    # Scale a 256-dimensional fixture to the authenticated calibration median.
    model = InstrumentedTorchFixture(dim=256, seed=0)
    tokens = [list(range(8, 16)) for _ in range(8)]
    norm = float(torch.linalg.vector_norm(model(tokens[0]).detach().float()))
    with torch.no_grad():
        model._param.mul_(CALIBRATION_MEDIAN_NORM / norm)
    return model, tokens


def test_fixture_relative_preflight_and_evaluation_pathway(tmp_path: Path) -> None:
    model, tokens = _relative_fixture()
    preflight = run_preflight_worker(
        {
            "stage": "numerical_preflight",
            "output_dir": str(tmp_path / "preflight"),
            "token_batches": tokens,
        },
        fixture_model=model,
        require_paid_authorization=False,
    )
    assert preflight["ok"] is True
    assert preflight["n_perturbations"] == 8 * 3 * 33
    assert preflight["relative_doses"] == list(RELATIVE_DOSES)
    hashes = preflight["carried_state_hashes"]
    chunks = []
    for start in (0, 4):
        result = run_relative_worker(
            {
                "stage": "relative_dose_positive_control",
                "output_dir": str(tmp_path / f"chunk_{start}"),
                "token_batches": tokens[start : start + 4],
                "prompt_start": start,
                "preflight_authenticated": True,
                "preflight_carried_hashes": hashes,
            },
            fixture_model=model,
            require_paid_authorization=False,
        )
        assert result["ok"] is True
        assert result["carried_state_consistent"] is True
        kinds = {row["kind"] for row in result["carried_state_consistency"]}
        assert kinds == {"treatment", "isotropic_control"}
        assert result["doses"] == list(RELATIVE_DOSES)
        assert result["n_isotropic_controls"] == N_ISOTROPIC_CONTROLS
        chunks.append(result)
    merged = aggregate_evaluation_chunks(
        chunks,
        expected_prompts=8,
        require_frozen_direction=False,
        require_success_gates=False,
        require_preflight_consistency=True,
    )
    assert merged["n_prompts"] == 8
    assert merged["chunks_merged_before_inference"] is True
    assert [row["dose"] for row in merged["p2f1"]["doses"]] == list(RELATIVE_DOSES)
    assert merged["never_pool_with_original_prospective"] is True
    with pytest.raises(PreflightError, match="authenticated numerical preflight"):
        run_relative_worker(
            {
                "stage": "relative_dose_positive_control",
                "output_dir": str(tmp_path / "missing_preflight"),
                "token_batches": tokens[:4],
            },
            fixture_model=model,
            require_paid_authorization=False,
        )
    bad_hashes = dict(hashes)
    bad_hashes["fixture-0"] = "0" * 64
    with pytest.raises(PreflightError, match="differs from authenticated"):
        run_relative_worker(
            {
                "stage": "relative_dose_positive_control",
                "output_dir": str(tmp_path / "mismatch"),
                "token_batches": tokens[:4],
                "preflight_authenticated": True,
                "preflight_carried_hashes": bad_hashes,
            },
            fixture_model=model,
            require_paid_authorization=False,
        )

    class _ControlDriftModel:
        def __init__(self, inner: InstrumentedTorchFixture) -> None:
            self.inner = inner
            self.dim = inner.dim
            self.cfg = inner.cfg
            self.n_condition_forwards = 0

        def parameters(self):
            return self.inner.parameters()

        def __call__(self, tokens=None, **kwargs):
            return self.inner(tokens, **kwargs)

        def capture_condition_a(self, **kwargs):
            return self.inner.capture_condition_a(**kwargs)

        def run_abcd_pack(self, **kwargs):
            pack = self.inner.run_abcd_pack(**kwargs)
            self.n_condition_forwards = self.inner.n_condition_forwards
            if kwargs.get("relative_dose") is None:
                drifted = list(pack["carried_state"])
                drifted[0] = float(drifted[0]) + 1.0
                pack = dict(pack)
                pack["carried_state"] = drifted
            return pack

    with pytest.raises(PreflightError, match="isotropic_control carried state"):
        run_relative_worker(
            {
                "stage": "relative_dose_positive_control",
                "output_dir": str(tmp_path / "control_mismatch"),
                "token_batches": tokens[:4],
                "preflight_authenticated": True,
                "preflight_carried_hashes": hashes,
            },
            fixture_model=_ControlDriftModel(model),
            require_paid_authorization=False,
        )
    with pytest.raises(PreflightError, match="caller-supplied direction or doses"):
        run_relative_worker(
            {
                "stage": "relative_dose_positive_control",
                "output_dir": str(tmp_path / "bad"),
                "token_batches": tokens,
                "relative_doses": [0.01, 0.02, 0.03],
                "preflight_authenticated": True,
                "preflight_carried_hashes": hashes,
            },
            fixture_model=model,
            require_paid_authorization=False,
        )


def test_terminal_decision_rule() -> None:
    numerical = classify_relative_outcome(
        numerical_ok=False,
        integrity_ok=True,
        directional_ok=True,
        superiority_ok=True,
        dominance_ok=True,
        mean_paired_positive=True,
    )
    assert numerical["terminal_decision"] == (
        "terminate_huginn_representation_intervention_pathway"
    )
    scientific = classify_relative_outcome(
        numerical_ok=True,
        integrity_ok=True,
        directional_ok=False,
        superiority_ok=False,
        dominance_ok=False,
        mean_paired_positive=False,
    )
    assert scientific["terminal_decision"] == (
        "adjudicate_architecture_replacement_versus_termination"
    )
    inconclusive = classify_relative_outcome(
        numerical_ok=True,
        integrity_ok=True,
        directional_ok=True,
        superiority_ok=False,
        dominance_ok=True,
        mean_paired_positive=True,
    )
    assert inconclusive["terminal_decision"] == "report_without_rerunning"
    passed = classify_relative_outcome(
        numerical_ok=True,
        integrity_ok=True,
        directional_ok=True,
        superiority_ok=True,
        dominance_ok=True,
        mean_paired_positive=True,
    )
    assert passed["terminal_decision"] == (
        "independently_audit_against_ipr03_clearance_requirements"
    )


def test_lifecycle_and_prep_preserve_original_hashes(tmp_path: Path) -> None:
    original_before = ORIGINAL_PREP_HASHES.read_bytes()
    launched = launch_relative_campaign(
        payload={"stage": "relative_dose_positive_control"},
        backend=_MockBackend(),
        output_dir=tmp_path / "lifecycle",
        require_paid_authorization=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
    )
    assert launched["ok"] is True
    payload = run_relative_prep(ROOT)
    assert payload["ok"] is True
    assert payload["campaign_id"] == CAMPAIGN_ID
    dest = ROOT / OUTPUT_DIR
    for name in (
        "REPORT.md",
        "METHODOLOGY_AMENDMENT.md",
        "relative_doses.json",
        "range_relationship.json",
        "expenditure.json",
        "artifact_hashes.json",
        "methodology_hash.json",
        "IPR-03-NUMERICAL-FAILURE-REVIEW.md",
    ):
        assert (dest / name).is_file()
    report = (dest / "REPORT.md").read_text(encoding="utf-8")
    assert "FAIL numerical" in report
    assert "full numerical precision" in report
    assert "explicit external approval" in report
    assert "$16.00" in report
    assert ORIGINAL_PREP_HASHES.read_bytes() == original_before
    assert (ROOT / ORIGINAL_OUTPUT_DIR / "artifact_hashes.json").is_file()
    classification = json.loads(
        (
            ROOT
            / "execution_records/ipr_03_prospective/production/classification.json"
        ).read_text(encoding="utf-8")
    )
    assert classification["classification"]["failure_class"] == "numerical_failure"
