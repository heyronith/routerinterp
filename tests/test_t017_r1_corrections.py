"""T017-R1 documentary corrections. Original FAIL verdict preserved."""

from __future__ import annotations

import hashlib

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r002.spec import (
    IPR04_OUTPUT_SHA256,
    IPR04_SCRIPT_SHA256,
)
from routerinterp.representations.r002.stats import student_t_ppf
from routerinterp.representations.r002.t017_r1 import compute_t017_r1_corrections


def test_student_t_ppf_matches_known_quantile() -> None:
    assert abs(student_t_ppf(0.975, 11) - 2.200985160082949) < 1e-8


def test_ipr04_evidence_archive_hashes() -> None:
    root = repo_root()
    script = root / "reviews/ipr_04_evidence/ipr04_reanalysis.py"
    output = root / "reviews/ipr_04_evidence/ipr04_reanalysis_output.json"
    assert hashlib.sha256(script.read_bytes()).hexdigest() == IPR04_SCRIPT_SHA256
    assert hashlib.sha256(output.read_bytes()).hexdigest() == IPR04_OUTPUT_SHA256
    text = (root / "reviews/IPR-04.md").read_text(encoding="utf-8")
    section_a = text.split("## Section B — Research team (do not edit Section A)")[0]
    assert "FAIL — REMEDIATION REQUIRED" in section_a
    assert "IPR-04-F1" in section_a
    assert "The no-go decision is upheld" in section_a
    assert (
        hashlib.sha256(section_a.encode("utf-8")).hexdigest()
        == "57c88d0245630efe6d43ac1f273f6ee08ad6a639f75d407fac0f830e72b6c7a3"
    )


def test_t017_r1_matches_ipr04_reanalysis() -> None:
    result = compute_t017_r1_corrections()
    assert result["matches_ipr04_reanalysis_within_1e-6"] is True
    assert result["registered_results_preserved"] is True
    assert result["fail_verdict_preserved"] is True
    assert result["original_synthesis_rewritten"] is False
    assert result["h1_tvd_both_signs"]["treatment_rank_among_25"] == 12
    assert result["natural_pattern_odd_even"]["treatment_abs_odd_rank_among_25"] == 25
    readout = result["readout_iteration2"]
    sd = readout["discovery_logit_sd_in_sample_folds"]
    assert abs(sd - 3.8849996067038477) < 1e-12
    assert readout["discovery_logit_sd_out_of_fold_iteration2"] > 0.0
