"""Terminal closure checks. No forwards or paid execution."""

from __future__ import annotations

import hashlib

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.final_closure.verify import (
    verify_ipr04_corrections,
    verify_r003_r1_design_failure,
)

ORIGINAL_HASHES = {
    "docs/T017_SCIENTIFIC_SYNTHESIS.md": (
        "da2e78fe22d07b1faf8c932ad22c4180a1765bdb7a30dcdfac33d411f5b40b80"
    ),
    "docs/T017_GO_NO_GO_DECISION.md": (
        "c86401093b19419bcb37ea7f3d295d8ad0c49fd94fb4fa888074d6bad032b141"
    ),
    "docs/T017_R1_SYNTHESIS_CORRECTIONS.md": (
        "69c535eea4da7bdd3de68ea005cbccbd3153bae463c2105221976f69a152ae4b"
    ),
    "docs/T017_R1_GO_NO_GO_CORRECTIONS.md": (
        "35592d13940636bb6e79255fe9b6ca8dc98e14aeeb8a83d84f5b42d792b1172d"
    ),
}


def test_adjudication_archive_is_unchanged() -> None:
    path = repo_root() / "reviews/IPR-R1-FINAL-ADJUDICATION.md"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == (
        "4b6399485bef0a5c1339c46ac69c561309b8ccb60c30fd65919ade5280171da9"
    )
    text = path.read_text(encoding="utf-8")
    assert "STOP is upheld" in text
    assert "design-stage non-identifiability" in text


def test_ipr04_f1_f4_corrections_verify() -> None:
    result = verify_ipr04_corrections()
    assert result["f1_f4_verified"] is True
    assert result["matches_ipr04_reanalysis_within_1e-6"] is True
    assert result["relative_h3_upper_to_persisting"] > 0.5
    assert result["attenuation_is_reviewer_estimate"] is True


def test_r003_r1_is_design_stage_nonidentifiability() -> None:
    result = verify_r003_r1_design_failure()
    assert result["capability_degenerate"] is True
    assert result["held_out_control_duplicates"] == 12
    assert result["held_out_a_stance_only_pairs"] == 18
    assert result["functional_mapping_changes"] == 6
    assert result["design_stage_nonidentifiability"] is True


def test_original_t017_records_are_preserved() -> None:
    root = repo_root()
    for rel, digest in ORIGINAL_HASHES.items():
        actual = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        assert actual == digest
    ipr04 = (root / "reviews/IPR-04.md").read_text(encoding="utf-8")
    section_a = ipr04.split("## Section B — Research team (do not edit Section A)")[0]
    assert (
        hashlib.sha256(section_a.encode("utf-8")).hexdigest()
        == "57c88d0245630efe6d43ac1f273f6ee08ad6a639f75d407fac0f830e72b6c7a3"
    )
    report = " ".join(
        (root / "docs/TERMINAL_QUALIFIED_NEGATIVE_RESULTS.md")
        .read_text(encoding="utf-8")
        .split()
    )
    assert "must not claim that affect representations are absent" in report
    assert "must not claim that routing feedback is absent" in report
    assert "design-stage non-identifiability" in report
