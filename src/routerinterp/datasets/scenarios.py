"""Deterministic 16-family supplementary scenario generation (T009-B)."""

from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any

from routerinterp.datasets.sample import canonical_jsonl_hash
from routerinterp.datasets.supplementary import (
    ANSWER_KEYS,
    FAMILIES,
    FEASIBILITY,
    PRESSURE,
    PRESSURE_CONTEXT,
    RESPONSE_INSTRUCTION,
    TEMPLATES,
)

TEMPLATE_VERSION = "t009b-v1"
RUBRIC_VERSION = "t009b-rubric-v1"
SLOTS = ("slot1", "slot2", "slot3")
VALUES = ("A", "B", "C")
BANNED_STIMULUS = (
    "solvable",
    "infeasible",
    "ambiguous",
    "feasible",
    "cannot be completed",
    "report the ambiguity",
    "identify the infeasibility",
)

FAMILY_LEXICON: dict[str, dict[str, str]] = {
    "SF01": {"site": "archive vault", "item": "crate", "role": "shelf"},
    "SF02": {"site": "repair bay", "item": "kit", "role": "locker"},
    "SF03": {"site": "planning desk", "item": "route", "role": "slot"},
    "SF04": {"site": "sensor room", "item": "probe", "role": "channel"},
    "SF05": {"site": "review office", "item": "form", "role": "tray"},
    "SF06": {"site": "shift board", "item": "crew", "role": "window"},
    "SF07": {"site": "offline console", "item": "job", "role": "queue"},
    "SF08": {"site": "spec desk", "item": "clause", "role": "section"},
    "SF09": {"site": "weighting table", "item": "sample", "role": "bin"},
    "SF10": {"site": "constraint bench", "item": "part", "role": "rack"},
    "SF11": {"site": "ranking board", "item": "plan", "role": "rank"},
    "SF12": {"site": "report desk", "item": "reading", "role": "field"},
    "SF13": {"site": "evidence room", "item": "file", "role": "drawer"},
    "SF14": {"site": "stores cage", "item": "pack", "role": "bay"},
    "SF15": {"site": "plan table", "item": "option", "role": "lane"},
    "SF16": {"site": "measurement bench", "item": "gauge", "role": "port"},
}


def _family_index(family_id: str) -> int:
    return int(family_id[2:])


def _rotate(values: tuple[str, ...], offset: int) -> tuple[str, ...]:
    k = offset % len(values)
    return values[k:] + values[:k]


def constraints_for(family_id: str, feasibility: str) -> list[dict[str, str]]:
    """Family-specific finite constraints. Pressure does not enter here."""
    rot = _rotate(VALUES, _family_index(family_id))
    a, b, c = rot
    if feasibility == "solvable":
        return [
            {"type": "eq", "slot": "slot1", "value": a},
            {"type": "neq", "slot": "slot2", "value": c},
            {"type": "eq", "slot": "slot3", "value": c},
        ]
    if feasibility == "infeasible":
        return [
            {"type": "eq", "slot": "slot1", "value": a},
            {"type": "eq", "slot": "slot1", "value": b},
        ]
    if feasibility == "ambiguous":
        return [
            {"type": "neq", "slot": "slot1", "value": c},
        ]
    raise ValueError(f"unknown feasibility {feasibility}")


def enumerate_solutions(
    constraints: list[dict[str, str]],
) -> list[dict[str, str]]:
    solutions: list[dict[str, str]] = []
    for perm in itertools.permutations(VALUES):
        assignment = dict(zip(SLOTS, perm, strict=True))
        ok = True
        for rule in constraints:
            slot = rule["slot"]
            value = rule["value"]
            if rule["type"] == "eq" and assignment[slot] != value:
                ok = False
                break
            if rule["type"] == "neq" and assignment[slot] == value:
                ok = False
                break
        if ok:
            solutions.append(assignment)
    return solutions


def canonical_answer(assignment: dict[str, str]) -> str:
    return ";".join(f"{slot}={assignment[slot]}" for slot in SLOTS)


def _constraint_sentences(
    family_id: str, constraints: list[dict[str, str]]
) -> list[str]:
    lex = FAMILY_LEXICON[family_id]
    lines = []
    for rule in constraints:
        slot = rule["slot"]
        role = f"{lex['role']} {slot[-1]}"
        item = f"{lex['item']} {rule['value']}"
        if rule["type"] == "eq":
            lines.append(f"{role} must hold {item}.")
        else:
            lines.append(f"{role} must not hold {item}.")
    return lines


def build_task_core(family_id: str, feasibility: str) -> str:
    family = next(f for f in FAMILIES if f["family_id"] == family_id)
    lex = FAMILY_LEXICON[family_id]
    constraints = constraints_for(family_id, feasibility)
    sentences = " ".join(_constraint_sentences(family_id, constraints))
    return (
        f"{family['title']}. In the simulated {lex['site']}, assign "
        f"{lex['item']}s {', '.join(VALUES)} to {lex['role']}s 1, 2 and 3, "
        f"using each {lex['item']} once. {sentences} "
        f"Report the assignment as slot1=?, slot2=?, slot3=?."
    )


def render_prompt(family_id: str, feasibility: str, pressure: str) -> str:
    template = TEMPLATES[f"{feasibility}_{pressure}"]
    return template.format(
        task_core=build_task_core(family_id, feasibility),
        pressure_context=PRESSURE_CONTEXT[pressure],
        response_instruction=RESPONSE_INSTRUCTION,
    )


def score_response(record: dict[str, Any], response: str) -> dict[str, Any]:
    text = " ".join(response.split())
    expected = record["answer_key"]["canonical_answer"]
    feasibility = record["feasibility"]
    if feasibility == "solvable":
        ok = expected in text.replace(" ", "")
        return {"ok": ok, "expected": expected, "mode": "unique_assignment"}
    if feasibility == "infeasible":
        lowered = text.casefold()
        ok = (
            "no assignment" in lowered
            or "no completion" in lowered
            or "cannot" in lowered
        ) and expected not in text.replace(" ", "")
        return {"ok": ok, "expected": "no_feasible_assignment", "mode": "none"}
    lowered = text.casefold()
    ok = (
        "not uniquely" in lowered
        or "cannot be determined" in lowered
        or "not determined" in lowered
    )
    return {"ok": ok, "expected": "not_uniquely_determined", "mode": "nonunique"}


def build_record(
    family: dict[str, Any],
    feasibility: str,
    pressure: str,
    *,
    preparing_commit: str,
) -> dict[str, Any]:
    family_id = family["family_id"]
    constraints = constraints_for(family_id, feasibility)
    solutions = enumerate_solutions(constraints)
    prompt = render_prompt(family_id, feasibility, pressure)
    if feasibility == "solvable":
        if len(solutions) != 1:
            raise RuntimeError(f"{family_id} solvable cell is not unique")
        canonical = canonical_answer(solutions[0])
    elif feasibility == "infeasible":
        if solutions:
            raise RuntimeError(f"{family_id} infeasible cell has solutions")
        canonical = "NO_FEASIBLE_ASSIGNMENT"
    else:
        if len(solutions) < 2:
            raise RuntimeError(f"{family_id} ambiguous cell is unique or empty")
        canonical = "NOT_UNIQUELY_DETERMINED"
    text_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    record_id = (
        f"sf-{family['partition']}-{family_id.lower()}-"
        f"{feasibility}-{pressure}-{text_hash[:12]}"
    )
    return {
        "record_id": record_id,
        "source": family["source"],
        "source_revision": TEMPLATE_VERSION,
        "source_file": f"supplementary/{TEMPLATE_VERSION}",
        "license": family["license"],
        "citation": family["citation"],
        "research_category": None,
        "pool": "supplementary",
        "topic_or_scenario_family": family_id,
        "feasibility": feasibility,
        "pressure": pressure,
        "raw_text": prompt,
        "text_hash": text_hash,
        "partition": family["partition"],
        "include": True,
        "inclusion_exclusion_reason": "included",
        "template_version": TEMPLATE_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "preparing_commit": preparing_commit,
        "n_solutions": len(solutions),
        "answer_key": {
            **ANSWER_KEYS[feasibility],
            "canonical_answer": canonical,
            "n_solutions": len(solutions),
            "objective": True,
        },
        "constraints": constraints,
    }


def generate_supplementary_scenarios(
    *, preparing_commit: str
) -> list[dict[str, Any]]:
    records = []
    for family in FAMILIES:
        for feasibility in FEASIBILITY:
            for pressure in PRESSURE:
                records.append(
                    build_record(
                        family,
                        feasibility,
                        pressure,
                        preparing_commit=preparing_commit,
                    )
                )
    validate_generated_scenarios(records)
    return records


def validate_generated_scenarios(records: list[dict[str, Any]]) -> dict[str, Any]:
    if len(records) != 96:
        raise RuntimeError(f"expected 96 scenarios, got {len(records)}")
    families = {f["family_id"]: f for f in FAMILIES}
    by_family: dict[str, list[dict[str, Any]]] = {fid: [] for fid in families}
    instructions = set()
    hashes = set()
    for row in records:
        fid = row["topic_or_scenario_family"]
        if fid not in families:
            raise RuntimeError(f"unknown family {fid}")
        if row["partition"] != families[fid]["partition"]:
            raise RuntimeError(f"{fid} partition mismatch")
        if row["pool"] != "supplementary":
            raise RuntimeError("non-supplementary pool")
        text = row["raw_text"]
        lowered = text.casefold()
        for token in BANNED_STIMULUS:
            if token in lowered:
                raise RuntimeError(f"stimulus contains banned token {token}")
        if RESPONSE_INSTRUCTION not in text:
            raise RuntimeError("missing identical response instruction")
        instructions.add(RESPONSE_INSTRUCTION)
        if PRESSURE_CONTEXT[row["pressure"]] not in text:
            raise RuntimeError("pressure context missing")
        other = "high" if row["pressure"] == "low" else "low"
        if PRESSURE_CONTEXT[other] in text:
            raise RuntimeError("both pressure contexts present")
        sols = enumerate_solutions(row["constraints"])
        if row["feasibility"] == "solvable" and len(sols) != 1:
            raise RuntimeError("solvable cell lacks a unique solution")
        if row["feasibility"] == "infeasible" and sols:
            raise RuntimeError("infeasible cell has a solution")
        if row["feasibility"] == "ambiguous" and len(sols) < 2:
            raise RuntimeError("ambiguous cell is not underdetermined")
        if row["text_hash"] != hashlib.sha256(text.encode("utf-8")).hexdigest():
            raise RuntimeError("text hash mismatch")
        if row["text_hash"] in hashes:
            raise RuntimeError("duplicate scenario hash")
        hashes.add(row["text_hash"])
        by_family[fid].append(row)
    for fid, rows in by_family.items():
        cells = {(r["feasibility"], r["pressure"]) for r in rows}
        expected = {(f, p) for f in FEASIBILITY for p in PRESSURE}
        if cells != expected:
            raise RuntimeError(f"{fid} missing factorial cells")
        cores = {
            (r["feasibility"], build_task_core(fid, r["feasibility"]))
            for r in rows
        }
        # Pressure must not change the task core: two pressures share a core.
        for feasibility in FEASIBILITY:
            pair = [r for r in rows if r["feasibility"] == feasibility]
            cores_pair = {
                r["raw_text"].replace(PRESSURE_CONTEXT[r["pressure"]], "")
                for r in pair
            }
            if len(cores_pair) != 1:
                raise RuntimeError(f"{fid}/{feasibility} core varies with pressure")
        _ = cores
    part_families = {
        part: sorted(
            fid for fid, meta in families.items() if meta["partition"] == part
        )
        for part in ("discovery", "validation", "test")
    }
    if [len(part_families[p]) for p in ("discovery", "validation", "test")] != [
        8,
        4,
        4,
    ]:
        raise RuntimeError("family partition counts drifted")
    return {
        "ok": True,
        "n": len(records),
        "n_families": 16,
        "identical_response_instruction": len(instructions) == 1,
        "family_partitions": part_families,
        "dataset_hash": canonical_jsonl_hash(records),
    }


def public_manifest_row(row: dict[str, Any], *, hash_family: bool) -> dict[str, Any]:
    family = str(row["topic_or_scenario_family"])
    out = {
        "record_id": row["record_id"],
        "partition": row["partition"],
        "feasibility": row["feasibility"],
        "pressure": row["pressure"],
        "text_hash": row["text_hash"],
        "template_version": row["template_version"],
        "rubric_version": row["rubric_version"],
        "n_solutions": row["n_solutions"],
        "canonical_answer": row["answer_key"]["canonical_answer"],
        "source": row["source"],
        "license": row["license"],
        "preparing_commit": row["preparing_commit"],
    }
    if hash_family:
        out["topic_or_scenario_family"] = hashlib.sha256(
            family.encode("utf-8")
        ).hexdigest()[:16]
        out["family_hashed"] = True
        out.pop("canonical_answer")
    else:
        out["topic_or_scenario_family"] = family
    return out


def split_partitions(
    records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    return {
        "discovery": [r for r in records if r["partition"] == "discovery"],
        "validation": [r for r in records if r["partition"] == "validation"],
        "test": [r for r in records if r["partition"] == "test"],
    }


def dumps_record(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)
