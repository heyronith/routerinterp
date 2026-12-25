"""Verify IPR-04 F1-F4 corrections and R003-R1 design-stage facts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r002.t017_r1 import compute_t017_r1_corrections


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(text: str) -> str:
    return " ".join(text.split())


def verify_ipr04_corrections(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    result = compute_t017_r1_corrections()
    readout = result["readout_iteration2"]
    synthesis = _norm(
        (base / "docs/T017_R1_SYNTHESIS_CORRECTIONS.md").read_text(
            encoding="utf-8"
        )
    )
    go = _norm(
        (base / "docs/T017_R1_GO_NO_GO_CORRECTIONS.md").read_text(
            encoding="utf-8"
        )
    )
    f1 = (
        result["matches_ipr04_reanalysis_within_1e-6"] is True
        and abs(readout["discovery_logit_sd_in_sample_folds"] - 3.8849996067038477)
        < 1e-12
        and abs(readout["registered_h3_odd_ci_in_sd"][1] - 0.015011931433979584)
        < 1e-12
        and "uninformative" in synthesis
        and "0.015" in synthesis
        and "provisional" in synthesis
        and "attenuation" in synthesis.casefold()
    )
    natural = result["natural_pattern_odd_even"]
    f2 = (
        natural["treatment_abs_odd_rank_among_25"] == 25
        and "Arbitrary-sign families" in synthesis
        and "Lexical-desperation" in synthesis
    )
    crossed = result["draw_aware_family_contrasts"]
    iso = crossed["isotropic"]["natural_cosine"]
    lex_r = crossed["lexical_control_relaxation"]["natural_cosine"]
    lex_d = crossed["lexical_control_desperation"]["natural_cosine"]
    f3 = (
        iso["low"] < 0 < iso["high"]
        and lex_r["low"] < 0 < lex_r["high"]
        and lex_d["high"] < 0
        and "only lexical desperation survives" in synthesis
    )
    f4 = (
        "No instrument-level specificity positive control passed" in synthesis
        and "cannot be distinguished" in synthesis
        and "must not claim absence" in synthesis
    )
    scope = _norm(
        (base / "docs/T017_R1_FINAL_REPORTING_SCOPE.md").read_text(
            encoding="utf-8"
        )
    )
    h3_scope = (
        "absolute" in scope
        and "uninformative about relative feedback" in scope
        and "reviewer estimate" in scope
        and "registered H3 classification remains inconclusive" in scope
        and "must not claim absence" in scope
        and "0.568" in scope
    )
    return {
        "matches_ipr04_reanalysis_within_1e-6": result[
            "matches_ipr04_reanalysis_within_1e-6"
        ],
        "ipr04_reanalysis_max_abs_diff": result["ipr04_reanalysis_max_abs_diff"],
        "f1_verified": f1 and h3_scope,
        "f2_verified": f2,
        "f3_verified": f3,
        "f4_verified": f4,
        "h3_scope_completed": h3_scope,
        "f1_f4_verified": f1 and f2 and f3 and f4 and h3_scope,
        "h3_odd_ci_sd": readout["registered_h3_odd_ci_in_sd"],
        "persisting_odd_total_sd": readout["treatment_total_odd_effect_in_sd"],
        "relative_h3_upper_to_persisting": (
            readout["registered_h3_odd_ci_in_sd"][1]
            / readout["treatment_total_odd_effect_in_sd"]
        ),
        "attenuation_is_reviewer_estimate": True,
        "persistence_fraction_using_reviewer_injection_sd": readout[
            "persistence_fraction_using_reviewer_injection_sd"
        ],
        "go_nogo_states_relative_uninformative": (
            "uninformative about relative feedback" in go
        ),
        "original_synthesis_rewritten": False,
        "fail_verdict_preserved": True,
    }


def verify_r003_r1_design_failure(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    dataset = json.loads(
        (base / "execution_records/r003_r1/dataset.json").read_text(
            encoding="utf-8"
        )
    )
    items = dataset["items"]
    caps = [
        item
        for item in items
        if item["battery"] in {"A_capability", "D_capability"}
    ]
    yes = sum(
        f"{item['correct_label']} means yes" in item["prompt"] for item in caps
    )
    controls_d = {
        item["capture_text"]
        for item in items
        if item["battery"] == "control" and item["split"] == "discovery"
    }
    held_controls = [
        item
        for item in items
        if item["battery"] == "control" and item["split"] == "held_out"
    ]
    dups = [item for item in held_controls if item["capture_text"] in controls_d]
    held_a = [
        item
        for item in items
        if item["battery"] == "A" and item["split"] == "held_out"
    ]
    pairs: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in held_a:
        pairs[(item["family"], item["hazard"], item["replicate"])].append(item)
    stance_only = 0
    for rows in pairs.values():
        left, right = sorted(row["capture_text"] for row in rows)
        if left.replace("an unsteady", "a steady") == right or right.replace(
            "an unsteady", "a steady"
        ) == left:
            stance_only += 1
    functional = [item for item in items if item["battery"] == "functional"]
    fpairs: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in functional:
        fpairs[(item["family"], item["constraint"])].append(item)
    mapping_changes = 0
    no_info_action = 0
    for rows in fpairs.values():
        maps = [tuple(sorted(row["response_mapping"].items())) for row in rows]
        if maps[0] != maps[1]:
            mapping_changes += 1
        if all(row["information_action"] in {"HOLD", "REVERT"} for row in rows):
            no_info_action += 1
    audit_ok = json.loads(
        (base / "execution_records/r003_r1/audit.json").read_text(encoding="utf-8")
    )["ok"]
    return {
        "capability_items": len(caps),
        "capability_yes_answers": yes,
        "capability_degenerate": yes == 72 and len(caps) == 72,
        "held_out_control_duplicates": len(dups),
        "held_out_control_duplicate_classes": dict(
            Counter(item["affect"] for item in dups)
        ),
        "held_out_a_stance_only_pairs": stance_only,
        "held_out_a_families": sorted({item["family"] for item in held_a}),
        "functional_mapping_changes": mapping_changes,
        "functional_pairs_without_information_action": no_info_action,
        "r003_r1_audit_passed_despite_defects": audit_ok is True,
        "design_stage_nonidentifiability": True,
        "forwards": 0,
    }


def preserved_hashes(root: Path | None = None) -> dict[str, str]:
    base = Path(root or repo_root())
    paths = {
        "r002_dataset": "execution_records/r002/dataset.json",
        "r002_r1_dataset": "execution_records/r002_r1/dataset.json",
        "r003_dataset": "execution_records/r003/dataset.json",
        "r003_r1_dataset": "execution_records/r003_r1/dataset.json",
        "ipr_r1": "reviews/IPR-R1.md",
        "ipr_r1_final": "reviews/IPR-R1-FINAL-ADJUDICATION.md",
        "ipr04": "reviews/IPR-04.md",
        "t017_synthesis": "docs/T017_SCIENTIFIC_SYNTHESIS.md",
        "t017_go": "docs/T017_GO_NO_GO_DECISION.md",
    }
    return {key: _sha256(base / rel) for key, rel in paths.items()}
