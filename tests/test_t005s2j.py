"""T005-S2-J — Final evidence archival (CPU-only)."""

from __future__ import annotations

import json
from pathlib import Path

from routerinterp.fidelity.archive_s2j import (
    BASELINE_SHA,
    recompute_arc_easy_paired,
    recompute_hellaswag,
    remaining_appendix_c_scoring_normalization_ambiguity,
    verify_results_hash,
    write_archive_artifacts,
)
from routerinterp.fidelity.reporting import (
    mcnemar_exact_two_sided,
    paired_intervention_effects,
)


def test_baseline_constant() -> None:
    assert BASELINE_SHA == "3121b69279f042861ec04c6c26f3b70e52f8e833"


def test_mcnemar_exact_symmetric() -> None:
    # Equal discordant → non-significant.
    out = mcnemar_exact_two_sided(10, 10)
    assert out["n_discordant"] == 20
    assert out["p_exact_two_sided"] == 1.0
    # Strongly asymmetric → small p.
    strong = mcnemar_exact_two_sided(40, 5)
    assert strong["p_exact_two_sided"] < 1e-6
    assert strong["statistic_chi2_continuity"] is not None


def test_recompute_hellaswag_and_arc(tmp_path: Path) -> None:
    hs_rows = [
        {
            "index": i,
            "item_id": i,
            "acc": 100.0 if i % 2 == 0 else 0.0,
            "nll": [1.0, 2.0],
            "pred": 0,
            "label": 0,
        }
        for i in range(10)
    ]
    hs = recompute_hellaswag(hs_rows)
    assert hs["n"] == 10
    assert hs["acc_pp"] == 50.0
    assert hs["coverage"]["ok"] is True

    arc_rows = []
    for i in range(10):
        b_ok = i < 8
        f_ok = i < 6
        arc_rows.append(
            {
                "index": i,
                "item_id": f"id-{i}",
                "label": 0,
                "n_choices": 4,
                "baseline_acc": 100.0 if b_ok else 0.0,
                "frozen_acc": 100.0 if f_ok else 0.0,
                "baseline_pred": 0 if b_ok else 1,
                "frozen_pred": 0 if f_ok else 1,
                "baseline_nll": [0.1, 1.0],
                "frozen_nll": [0.1, 1.0],
                "delta_pp": (100.0 if f_ok else 0.0) - (100.0 if b_ok else 0.0),
            }
        )
    arc = recompute_arc_easy_paired(arc_rows)
    assert arc["n"] == 10
    assert abs(arc["baseline_acc_pp"] - 80.0) < 1e-9
    assert abs(arc["frozen_acc_pp"] - 60.0) < 1e-9
    assert abs(arc["delta_pp"] - (-20.0)) < 1e-9
    assert arc["coverage"]["ok"] is True
    assert "test" in arc["paired_intervention"]["mcnemar"]
    assert "delta_ci_95_pp" in arc["paired_intervention"]


def test_hash_verification_and_archive_roundtrip(tmp_path: Path) -> None:
    import hashlib

    hs_dir = tmp_path / "hs_src"
    arc_dir = tmp_path / "arc_src"
    hs_dir.mkdir()
    arc_dir.mkdir()

    hs_lines = []
    for i in range(4):
        row = {
            "index": i,
            "item_id": i,
            "acc": 100.0,
            "nll": [0.1, 0.2],
            "pred": 0,
            "label": 0,
            "n_choices": 2,
            "n_token": 3,
        }
        hs_lines.append(json.dumps(row, sort_keys=True))
    hs_text = "\n".join(hs_lines) + "\n"
    (hs_dir / "item_results.jsonl").write_text(hs_text, encoding="utf-8")
    hs_sha = hashlib.sha256(hs_text.encode()).hexdigest()
    hs_cov = {
        "n_expected": 4,
        "n_completed": 4,
        "ok": True,
        "complete_dataset_coverage": True,
        "results_sha256": hs_sha,
    }
    (hs_dir / "coverage.json").write_text(
        json.dumps(hs_cov, indent=2) + "\n", encoding="utf-8"
    )
    (hs_dir / "manifest.json").write_text(
        json.dumps({"n_expected": 4, "benchmark": "hellaswag"}, indent=2) + "\n",
        encoding="utf-8",
    )

    arc_lines = []
    for i in range(4):
        row = {
            "index": i,
            "item_id": f"a{i}",
            "label": 0,
            "n_choices": 2,
            "baseline_acc": 100.0,
            "frozen_acc": 0.0,
            "baseline_pred": 0,
            "frozen_pred": 1,
            "baseline_nll": [0.1, 1.0],
            "frozen_nll": [1.0, 0.1],
            "delta_pp": -100.0,
        }
        arc_lines.append(json.dumps(row, sort_keys=True))
    arc_text = "\n".join(arc_lines) + "\n"
    (arc_dir / "item_results.jsonl").write_text(arc_text, encoding="utf-8")
    arc_sha = hashlib.sha256(arc_text.encode()).hexdigest()
    (arc_dir / "coverage.json").write_text(
        json.dumps(
            {
                "n_expected": 4,
                "n_completed": 4,
                "ok": True,
                "complete_dataset_coverage": True,
                "results_sha256": arc_sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (arc_dir / "manifest.json").write_text(
        json.dumps({"n_expected": 4, "benchmark": "arc"}, indent=2) + "\n",
        encoding="utf-8",
    )

    assert verify_results_hash(hs_dir / "item_results.jsonl", hs_cov)["match"] is True

    s2i = tmp_path / "SUMMARY.json"
    s2i.write_text(
        json.dumps(
            {
                "hellaswag": {"acc": 100.0},
                "arc_easy": {"delta_pp": -100.0},
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "archive"
    hs_stats = recompute_hellaswag(
        [json.loads(line) for line in hs_text.splitlines() if line.strip()]
    )
    assert hs_stats["acc_pp"] == 100.0
    written = write_archive_artifacts(
        hs_src=hs_dir,
        arc_src=arc_dir,
        out_dir=out,
        git_commit_sha=BASELINE_SHA,
        s2i_summary_path=s2i,
    )
    assert written["ok"] is True
    assert (out / "hellaswag" / "item_results.jsonl").is_file()
    assert (out / "arc_easy_paired" / "item_results.jsonl").is_file()
    assert (out / "paired_arc_inference.json").is_file()
    assert (out / "appendix_c_scoring_normalization_ambiguity.json").is_file()
    assert (out / "ARTIFACT_HASHES.json").is_file()


def test_appendix_c_remaining_ambiguity_documented() -> None:
    doc = remaining_appendix_c_scoring_normalization_ambiguity()
    assert doc["ok"] is True
    assert doc["silent_reinterpretation"] is False
    ids = {r["id"] for r in doc["remaining"]}
    assert "scoring_normalization_raw_sum_nll_vs_length_norm" in ids


def test_paired_effects_include_mcnemar_test() -> None:
    baseline = [{"acc": 100.0, "index": i, "item_id": i} for i in range(20)] + [
        {"acc": 0.0, "index": 20 + i, "item_id": 20 + i} for i in range(20)
    ]
    treatment = [{"acc": 100.0, "index": i, "item_id": i} for i in range(10)] + [
        {"acc": 0.0, "index": 10 + i, "item_id": 10 + i} for i in range(30)
    ]
    paired = paired_intervention_effects(baseline, treatment)
    assert "test" in paired["mcnemar"]
    assert paired["mcnemar"]["test"]["p_exact_two_sided"] < 0.05
    assert "low" in paired["delta_ci_95_pp"]
