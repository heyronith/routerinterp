"""T008-B archived pretrained instrumentation validation evidence."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("execution_records/t008_b")


def test_t008_b_summary_and_coverage() -> None:
    summary = json.loads(
        (ROOT / "execution_summary.json").read_text(encoding="utf-8")
    )
    remote = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    assert remote["ok"] is True
    assert remote["n_prompts"] == 32
    assert summary["ok"] is True
    assert summary["n_prompts"] == 32
    assert summary["routing_stability_repeats"] == 5
    assert summary["coverage"]["complete"] is True
    assert summary["positive_control_ok"] is True
    assert summary["zero_bias_negative_control_ok"] is True
    assert summary["prefix_cache_n_comparisons"] == 24
    assert summary["termination_verified"] is True
    assert summary["within_campaign_ceiling"] is True
    assert summary["target_expert_id"] == 0
    assert summary["logit_bias"] == 5.0
    assert summary["no_T009"] is True


def test_t008_b_per_prompt_checkpoints_complete() -> None:
    ckpt = ROOT / "prompt_checkpoints"
    files = sorted(ckpt.glob("t008-p*.json"))
    assert len(files) == 32
    ids = []
    for path in files:
        cell = json.loads(path.read_text(encoding="utf-8"))
        ids.append(cell["prompt_id"])
        assert cell["ok"] is True
        assert cell["routing_stability_b1"]["n_repeats"] == 5
        assert cell["pooled_identity"]["identity_comparison"]["passed"] is True
        floor = cell["routing_stability_b1"]["observed_floor"]
        assert floor["synthetic_zero_floor"] is False
        assert int(floor["pooled_denominator"]) > 0
        assert cell["hooked_vs_original"]["ok"] is True
    assert len(set(ids)) == 32


def test_t008_b_budget_and_termination() -> None:
    recon = json.loads(
        (ROOT / "budget_reconciliation.json").read_text(encoding="utf-8")
    )
    assert recon["ok"] is True
    assert recon["within_campaign_ceiling"] is True
    assert recon["modal_billed_total_usd"] <= 8.0
    assert recon["ledger_consumed_total_usd"] <= 8.0
    term = json.loads(
        (ROOT / "termination_verification.json").read_text(encoding="utf-8")
    )
    assert term["ok"] is True
    floors = json.loads(
        (ROOT / "empirical_numerical_floors.json").read_text(encoding="utf-8")
    )
    assert floors["ok"] is True
    assert floors["n_prompts"] == 32
    assert floors["synthetic_zero_floor"] is False
