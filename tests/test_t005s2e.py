"""T005-S2-E — Behavioral fidelity pilot preflight + activation ($2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.approvals import is_activatable, load_approvals
from routerinterp.fidelity.cache_boundary import (
    H1_MEASUREMENT_LAYERS,
    expected_h1_routing_keys,
    expected_h2_routing_keys,
    local_boundary4_smoke,
)
from routerinterp.fidelity.frozen_expert import parse_arc_easy_row
from routerinterp.fidelity.pilot import appendix_c_scoring_verification
from routerinterp.fidelity.pilot_data import (
    default_staging_dir,
    load_attached_pilot_examples,
    parse_all_selected_locally,
)
from routerinterp.fidelity.pilot_job import (
    accept_pilot_remote_result,
    run_local_synthetic_pilot_job,
)
from routerinterp.models.pilot_estimate import (
    PILOT_CEILING_USD,
    PILOT_RUN_ID,
    PILOT_TASK_ID,
    proposed_pilot_authorization_row,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def test_authorization_activated_within_two_dollars() -> None:
    row = proposed_pilot_authorization_row()
    assert row["status"] == "active"
    assert row["max_budget_usd"] == PILOT_CEILING_USD == 2.0
    matches = [
        r
        for r in load_approvals()
        if r.task_id == PILOT_TASK_ID and r.run_id == PILOT_RUN_ID
    ]
    assert len(matches) == 1
    assert matches[0].status == "active"
    assert is_activatable(matches[0]) is True
    from modal_jobs.pilot_runtime import require_active_pilot_auth

    require_active_pilot_auth()


def test_appendix_c_against_primary_sources() -> None:
    v = appendix_c_scoring_verification()
    assert v["ok"] is True
    ids = {c["id"] for c in v["checks"]}
    assert "primary_doc_appendix_c" in ids
    assert "runtime_flag_wired" in ids


def test_arc_numeric_and_variable_choice_parse() -> None:
    numeric = parse_arc_easy_row(
        {
            "id": "NYSED_num",
            "question": "Q?",
            "choices": {"1": "a", "2": "b", "3": "c", "4": "d"},
            "label": "2",
        },
        index=0,
    )
    assert numeric.label == 1
    assert len(numeric.choices) == 4
    three = parse_arc_easy_row(
        {
            "id": "three",
            "question": "Q?",
            "choices": {"A": "x", "B": "y", "C": "z"},
            "label": "B",
        },
        index=1,
    )
    assert three.label == 1
    assert len(three.choices) == 3
    five = parse_arc_easy_row(
        {
            "id": "five",
            "question": "Q?",
            "choices": {
                "A": "a",
                "B": "b",
                "C": "c",
                "D": "d",
                "E": "e",
            },
            "label": "E",
        },
        index=2,
    )
    assert five.label == 4
    assert len(five.choices) == 5


def test_h1_three_layer_and_h2_routing_key_completeness() -> None:
    assert H1_MEASUREMENT_LAYERS == 3
    smoke = local_boundary4_smoke(seed=0)
    assert smoke["ok"] is True
    assert smoke["h1_cache_boundary"]["h1_measurement_layers"] == 3
    assert smoke["h1_cache_boundary"]["expected_n_keys"] == 3
    assert smoke["h1_cache_boundary"]["routing_key_completeness_ok"] is True
    assert smoke["h2_cache_boundary"]["routing_key_completeness_ok"] is True
    cfg = tiny_fixture_config(loop_times=8)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    h1_keys = expected_h1_routing_keys(model)
    h2_keys = expected_h2_routing_keys(model)
    assert len(h1_keys) == 3
    assert len(h2_keys) == (8 - 4) * 3 + 2


def test_parse_all_100_from_staged_pilot_data() -> None:
    staging = default_staging_dir()
    if not (staging / "manifest.json").is_file():
        pytest.skip("pilot_data not staged (run parse_all_selected_locally first)")
    hs, arc, meta = load_attached_pilot_examples(staging)
    assert len(hs) == 100
    assert len(arc) == 100
    assert len(set(meta["hellaswag_item_ids"])) == 100
    assert len(set(meta["arc_easy_item_ids"])) == 100


def test_parse_all_selected_requires_local_cache() -> None:
    try:
        result = parse_all_selected_locally()
    except FileNotFoundError:
        pytest.skip("normalized corpora not cached locally")
    assert result["ok"] is True
    assert result["hash_verification"]["ok"] is True


def test_synthetic_accept_with_expected_n(tmp_path: Path) -> None:
    result = run_local_synthetic_pilot_job(fixture_dir=tmp_path / "fx", seed=0)
    assert result["status"] == "ok"
    accept_pilot_remote_result(result, expected_n=8)
    assert result["h1_cache_boundary"]["routing_key_completeness_ok"] is True
    assert result["h2_cache_boundary"]["routing_key_completeness_ok"] is True
