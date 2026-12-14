"""T005-S2-B — Executable fidelity validation (local; $0)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import torch

from routerinterp.execution.campaign_monitor import (
    default_operation_limits,
    run_monitor_loop,
    verify_cancellation,
)
from routerinterp.fidelity.frozen_expert import (
    evaluate_arc_easy_frozen_delta,
    frozen_expert_arc_easy_protocol,
    parse_arc_easy_row,
)
from routerinterp.fidelity.hellaswag import (
    HELLASWAG_MAX_TEXT_LEN,
    HELLASWAG_N_CHOICES,
    HELLASWAG_N_FULL,
    evaluate_hellaswag,
    hellaswag_native_protocol,
    hellaswag_preprocess,
    parse_hellaswag_row,
    render_hellaswag_example,
)
from routerinterp.fidelity.l40s_plan import (
    calibration_only_l40s_plan,
    hellaswag_forward_count,
    staged_l40s_fidelity_plan,
)
from routerinterp.fidelity.prepare import verify_t005s1_artifact_hashes
from routerinterp.fidelity.prepare_s2b import build_s2b_report, write_s2b_artifacts
from routerinterp.fidelity.scoring import (
    IGNORE_INDEX,
    accuracy_from_choice_nll,
    continuation_token_nll,
)
from routerinterp.fidelity.targets import (
    ARC_EASY_FROZEN_DELTA_PP,
    HELLASWAG_PUBLISHED_ACC_PP,
    check_arc_easy_frozen_delta,
    check_hellaswag_target,
    locked_behavioral_targets,
)
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.fidelity.throughput import (
    MODES,
    SEQUENCE_LENGTHS,
    conservative_sec_per_full_forward,
    measure_throughput_matrix,
    smoke_linear_sec_per_full_forward,
    throughput_benchmark_protocol,
)
from routerinterp.fidelity.xllm_reference import independent_xllm_reference_path
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.moe import topk_sigmoid_route


class _FakeTok:
    """Deterministic character tokenizer with BOS=0 for evaluator tests."""

    def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [max(1, (ord(c) % 50) + 1) for c in text]
        if bos:
            ids = [0] + ids
        if eos:
            ids = ids + [1]
        return ids or ([0] if bos else [])


def test_t005s1_evidence_preserved() -> None:
    check = verify_t005s1_artifact_hashes()
    assert check["ok"] is True
    assert check["mismatches"] == []
    assert check["missing"] == []


def test_published_targets_locked() -> None:
    targets = locked_behavioral_targets()
    assert targets["locked"] is True
    assert targets["B1_hellaswag_val_0shot_acc"]["published_target_pp"] == 55.10
    assert targets["B2_arc_easy_frozen_expert"]["published_delta_pp"] == -9.6
    assert HELLASWAG_PUBLISHED_ACC_PP == 55.10
    assert ARC_EASY_FROZEN_DELTA_PP == -9.6
    assert check_hellaswag_target(55.10)["pass"] is True
    assert check_hellaswag_target(53.0)["pass"] is False
    assert check_arc_easy_frozen_delta(-9.6)["pass"] is True
    assert check_arc_easy_frozen_delta(9.6)["pass"] is False  # wrong sign


def test_thresholds_include_locked_values() -> None:
    thr = fidelity_acceptance_thresholds()
    b1 = thr["behavioral"]["B1_hellaswag_val_0shot_acc"]
    assert b1["published_target_pp"] == 55.10
    assert b1["published_target_status"] == "locked_from_primary_source"
    b2 = thr["behavioral"]["B2_arc_easy_frozen_expert"]
    assert b2["published_delta_pp"] == -9.6


def test_hellaswag_preprocess_and_tokenize() -> None:
    text = hellaswag_preprocess("  Hello [title] world [foo] bar  ")
    assert "[" not in text
    assert text.startswith("Hello.")
    assert "world" in text and "bar" in text
    row = {
        "activity_label": "Roof",
        "ctx_a": "A man is sitting on a roof.",
        "ctx_b": "he",
        "endings": [
            "is using wrap to wrap a pair of skis.",
            "is ripping level tiles off.",
            "is holding a rubik's cube.",
            "starts pulling up roofing on a roof.",
        ],
        "label": 3,
    }
    ex = parse_hellaswag_row(row, index=0)
    choices, label = render_hellaswag_example(ex, _FakeTok(), max_text_len=64)
    assert label == 3
    assert len(choices) == HELLASWAG_N_CHOICES
    for choice in choices:
        assert len(choice.input_ids) == len(choice.target_ids)
        assert any(t != IGNORE_INDEX for t in choice.target_ids)


def test_continuation_nll_and_accuracy() -> None:
    logits = torch.zeros(1, 3, 5)
    # Make token 2 strongly preferred at every position.
    logits[0, :, 2] = 10.0
    targets = torch.tensor([[IGNORE_INDEX, 2, 2]])
    nll, n_tok = continuation_token_nll(logits, targets)
    assert float(n_tok[0]) == 2.0
    assert float(nll[0]) < 0.1
    assert accuracy_from_choice_nll([3.0, 1.0, 2.0, 4.0], 1) == 100.0
    assert accuracy_from_choice_nll([0.1, 1.0, 2.0, 4.0], 1) == 0.0


def test_hellaswag_evaluator_on_tiny_model() -> None:
    model = build_tiny_huginn(seed=1)
    row = {
        "activity_label": "Test",
        "ctx_a": "A cat sits.",
        "ctx_b": "it",
        "endings": ["purrs.", "flies.", "melts.", "vanishes."],
        "label": 0,
    }
    result = evaluate_hellaswag(
        model,
        [parse_hellaswag_row(row, index=0)],
        _FakeTok(),
        max_text_len=32,
    )
    assert result["n"] == 1
    assert result["n_choices_per_example"] == 4
    assert result["n_full_forwards"] == 4
    assert result["acc"] in {0.0, 100.0}


def test_frozen_routing_recomputes_scores() -> None:
    torch.manual_seed(0)
    x0 = torch.randn(1, 4, 8)
    x1 = torch.randn(1, 4, 8)
    w = torch.randn(6, 8)
    natural = topk_sigmoid_route(x0, w, n_experts=6, topk=2)
    frozen = topk_sigmoid_route(
        x1, w, n_experts=6, topk=2, fixed_indices=natural.indices
    )
    assert torch.equal(frozen.indices, natural.indices)
    # Scores must be recomputed from x1 — generally differ from natural.
    assert not torch.allclose(frozen.scores, natural.scores)
    # Renormalized top-2.
    assert torch.allclose(frozen.scores.sum(dim=-1), torch.ones(1, 4), atol=1e-5)


def test_huginn_frozen_expert_flag_changes_path() -> None:
    model = build_tiny_huginn(seed=2)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 5))
    base = model(tokens)
    frozen = model(tokens, freeze_expert_identities_after_first_iteration=True)
    assert base.shape == frozen.shape
    out = model(
        tokens,
        return_intermediates=True,
        freeze_expert_identities_after_first_iteration=True,
    )
    assert isinstance(out, dict)
    assert out["frozen_expert_identities"] is not None
    # One entry per recurrent physical layer.
    assert len(out["frozen_expert_identities"]) == model.cfg.huginn_recurrent_layers


def test_arc_easy_baseline_and_frozen() -> None:
    model = build_tiny_huginn(seed=3)
    row = {
        "question": "Which is a liquid at room temperature?",
        "choices": {"A": "ice", "B": "water", "C": "steam", "D": "rock"},
        "label": "B",
    }
    ex = parse_arc_easy_row(row, index=0)
    result = evaluate_arc_easy_frozen_delta(model, [ex], _FakeTok(), max_text_len=48)
    assert "baseline" in result and "frozen" in result
    assert "delta_pp" in result
    assert result["n_full_forwards"] == 8  # 4 choices × 2 modes


def test_independent_reference_path() -> None:
    path = independent_xllm_reference_path()
    assert path["ok"] is True
    assert path["independent_of_runtime_self_consistency"] is True
    sites = path["paths"]["routing_activations_logits"]["site_capture"]["sites"]
    assert sites["logits_finite"] is True
    assert sites["n_routing_traces"] == sites["layer_calls"]
    assert len(path["inaccessible_upstream_components"]) >= 3


def test_throughput_matrix_separates_h1_h2() -> None:
    proto = throughput_benchmark_protocol()
    assert proto["sequence_lengths"] == list(SEQUENCE_LENGTHS)
    assert set(proto["modes"]) == set(MODES)
    assert proto["prefix_h1_h2_measured_separately"] is True
    measured = measure_throughput_matrix(
        sequence_lengths=(32,),
        repeats=1,
        warmup=0,
        seed=0,
        device="cpu",
    )
    modes = {c["mode"] for c in measured["cells"]}
    assert modes == set(MODES)
    for cell in measured["cells"]:
        if cell["mode"] in {"h1_continuation", "h2_continuation"}:
            assert "continuation_cost_factor_vs_full" in cell


def test_cost_uses_choice_counts_and_no_caps() -> None:
    assert hellaswag_forward_count(100) == 400
    assert hellaswag_forward_count(HELLASWAG_N_FULL) == HELLASWAG_N_FULL * 4
    # Uncapped smoke-linear at 256 is well above the old 2.5s artificial cap.
    uncapped = smoke_linear_sec_per_full_forward(256)
    conservative = conservative_sec_per_full_forward(256)
    assert uncapped > 2.5
    assert conservative == uncapped * 1.25
    calib = calibration_only_l40s_plan()
    assert calib["ceiling_usd"] == 2.0
    assert calib["within_ceiling"] is True
    assert calib["authorized"] is False
    plan = staged_l40s_fidelity_plan()
    assert plan["timing_caps_removed"] is True
    assert plan["within_calibration_ceiling"] is True
    assert "hellaswag_n100" in {s["name"] for s in plan["deferred_stages"]}
    hs100 = next(s for s in plan["deferred_stages"] if s["name"] == "hellaswag_n100")
    assert hs100["choice_accounting"]["n_full_forwards"] == 400


def test_monitor_heartbeat_deadline_cancel(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    final = tmp_path / "final"
    runtime.mkdir()
    final.mkdir()
    stop = final / "monitor_stop"
    state_path = final / "monitor_state.json"
    log_path = final / "monitor.log"
    (runtime / "t005s2b_throughput_calibration_inflight.json").write_text(
        json.dumps(
            {
                "operation": "throughput_calibration",
                "app_id": "ap-test-dead",
            }
        ),
        encoding="utf-8",
    )

    def _stop_soon() -> None:
        time.sleep(0.2)
        stop.write_text("stop\n", encoding="utf-8")

    threading.Thread(target=_stop_soon, daemon=True).start()
    run_monitor_loop(
        runtime_dir=runtime,
        final_dir=final,
        stop_path=stop,
        state_path=state_path,
        log_path=log_path,
        poll_seconds=0.05,
        heartbeat_seconds=0.05,
        limits={"throughput_calibration": 0.0},
        cancel_lookup=lambda app_id: {"status": "cancelled", "app_id": app_id},
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    types = {e["type"] for e in state["events"]}
    assert "heartbeat" in types
    assert "deadline_breach" in types
    assert "cancellation_verification" in types
    assert state["cancellations"][0]["cancelled"] is True
    assert default_operation_limits()["throughput_calibration"] > 0
    demo = verify_cancellation(
        app_id="ap-x",
        operation="op",
        lookup=lambda _a: {"status": "running"},
    )
    assert demo["cancelled"] is False


def test_s2b_report_and_artifacts(tmp_path: Path) -> None:
    report = build_s2b_report(run_local_throughput=True)
    assert report["authorization_usd"] == 0
    assert report["ok"] is True
    assert report["hellaswag"]["published_target"]["value"] == 55.10
    assert report["hellaswag"]["max_text_len"] == HELLASWAG_MAX_TEXT_LEN
    assert report["frozen_expert_arc_easy"]["comparison"]["published_delta_pp"] == -9.6
    out = write_s2b_artifacts(out_dir=tmp_path, run_local_throughput=False)
    assert (tmp_path / "SUMMARY.json").is_file()
    assert (tmp_path / "ARTIFACT_HASHES.json").is_file()
    assert out["artifact_count"] >= 10
    assert hellaswag_native_protocol()["executed"] is False
    assert frozen_expert_arc_easy_protocol()["dataset_downloaded"] is False
