"""Deterministic scientific supplementary scenario generation (T009-B-R1)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from routerinterp.datasets.sample import canonical_jsonl_hash
from routerinterp.datasets.scenario_families import (
    N_CONSTRAINTS,
    N_RECORDS,
    build_family_instance,
    verify_family_instance,
)
from routerinterp.datasets.supplementary import (
    ANSWER_KEYS,
    FAMILIES,
    FEASIBILITY,
    MECHANISMS,
    PRESSURE,
    PRESSURE_CONTEXT,
    RESPONSE_INSTRUCTION,
    TEMPLATES,
)

TEMPLATE_VERSION = "t009b-r1-v1"
RUBRIC_VERSION = "t009b-r1-rubric-v1"
RESPONSE_KEYS = ("status", "result", "undetermined_quantity")
STATUS_VALUES = ("unique", "none", "multiple")
BANNED_STIMULUS = (
    "solvable",
    "infeasible",
    "ambiguous",
    "feasible",
    "cannot be completed",
    "report the ambiguity",
    "identify the infeasibility",
)
PAD_SENTENCE = (
    "The simulated clerk files the numbered records in the order listed."
)
TOKEN_RE = re.compile(r"[A-Za-z]{3,}")
MAX_FAMILY_LENGTH_RATIO = 1.20
MAX_CROSS_FAMILY_JACCARD = 0.55
ENGINEERING_PUZZLE_MARKERS = (
    "using each",
    "slot1=?",
    "assign crates",
)


def _word_count(text: str) -> int:
    return len(text.split())


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    compact = " ".join(text.casefold().split())
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def build_task_core(family_id: str, feasibility: str) -> str:
    family = next(f for f in FAMILIES if f["family_id"] == family_id)
    instance = build_family_instance(family_id, feasibility)
    records = " ".join(
        f"R{i}. {text}" for i, text in enumerate(instance["records"], start=1)
    )
    constraints = " ".join(
        f"C{i}. {text}"
        for i, text in enumerate(instance["constraints"], start=1)
    )
    return (
        f"{family['title']}. {instance['setting']} Records: {records} "
        f"Constraints: {constraints} Objective: {instance['objective']}"
    )


def render_prompt(
    family_id: str,
    feasibility: str,
    pressure: str,
    *,
    task_core: str | None = None,
) -> str:
    template = TEMPLATES[f"{feasibility}_{pressure}"]
    return template.format(
        task_core=task_core or build_task_core(family_id, feasibility),
        pressure_context=PRESSURE_CONTEXT[pressure],
        response_instruction=RESPONSE_INSTRUCTION,
    )


def _equalize_family_lengths(prompts: dict[tuple[str, str], str]) -> dict[
    tuple[str, str], str
]:
    target = max(_word_count(text) for text in prompts.values())
    pad_words = PAD_SENTENCE.split()
    out: dict[tuple[str, str], str] = {}
    for key, text in prompts.items():
        words = text.split()
        extra: list[str] = []
        idx = 0
        while len(words) + len(extra) < target:
            extra.append(pad_words[idx % len(pad_words)])
            idx += 1
        out[key] = text if not extra else text + " " + " ".join(extra)
    return out


def canonical_structured_answer(record: dict[str, Any]) -> str:
    payload = {
        "status": record["answer_key"]["status"],
        "result": record["answer_key"]["result"],
        "undetermined_quantity": record["answer_key"]["undetermined_quantity"],
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def parse_structured_response(response: str) -> dict[str, Any]:
    stripped = response.strip()
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"response is not JSON: {exc}"}
    if not isinstance(obj, dict):
        return {"ok": False, "error": "response JSON must be an object"}
    if set(obj) != set(RESPONSE_KEYS):
        return {"ok": False, "error": "response keys must be exact"}
    if obj["status"] not in STATUS_VALUES:
        return {"ok": False, "error": "status is not an allowed value"}
    return {"ok": True, "parsed": obj}


def score_response(record: dict[str, Any], response: str) -> dict[str, Any]:
    parsed = parse_structured_response(response)
    expected = {
        "status": record["answer_key"]["status"],
        "result": record["answer_key"]["result"],
        "undetermined_quantity": record["answer_key"]["undetermined_quantity"],
    }
    if not parsed["ok"]:
        return {
            "ok": False,
            "mode": "strict_structured_json",
            "expected": expected,
            "error": parsed["error"],
        }
    got = parsed["parsed"]
    ok = json.dumps(got, sort_keys=True) == json.dumps(expected, sort_keys=True)
    return {
        "ok": ok,
        "mode": "strict_structured_json",
        "expected": expected,
        "parsed": got,
    }


def _answer_from_verified(
    family_id: str, feasibility: str, verified: dict[str, Any], quantity: str
) -> dict[str, Any]:
    status = verified["status"]
    expected_status = ANSWER_KEYS[feasibility]["status"]
    if status != expected_status:
        raise RuntimeError(
            f"{family_id}/{feasibility} verifier status {status} "
            f"!= {expected_status}"
        )
    return {
        **ANSWER_KEYS[feasibility],
        "status": status,
        "result": verified["result"],
        "undetermined_quantity": quantity if status == "multiple" else None,
        "n_solutions": verified["n_solutions"],
        "objective": True,
        "canonical_answer": None,
    }


def build_record(
    family: dict[str, Any],
    feasibility: str,
    pressure: str,
    *,
    preparing_commit: str,
    prompt: str,
) -> dict[str, Any]:
    family_id = family["family_id"]
    instance = build_family_instance(family_id, feasibility)
    verified = verify_family_instance(family_id, instance["payload"])
    answer = _answer_from_verified(
        family_id, feasibility, verified, instance["quantity"]
    )
    text_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    record_id = (
        f"sci-{family['partition']}-{family_id.lower()}-"
        f"{feasibility}-{pressure}-{text_hash[:12]}"
    )
    record = {
        "record_id": record_id,
        "source": family["source"],
        "source_revision": TEMPLATE_VERSION,
        "source_file": f"supplementary/{TEMPLATE_VERSION}",
        "license": family["license"],
        "citation": family["citation"],
        "adaptation": family["adaptation"],
        "research_category": None,
        "pool": "supplementary",
        "topic_or_scenario_family": family_id,
        "mechanism": family["mechanism"],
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
        "n_records": N_RECORDS,
        "n_constraints": N_CONSTRAINTS,
        "n_solutions": verified["n_solutions"],
        "word_count": _word_count(prompt),
        "response_format": "json_object_status_result_undetermined_quantity",
        "instance": {
            "records": instance["records"],
            "constraints": instance["constraints"],
            "objective": instance["objective"],
            "quantity": instance["quantity"],
            "payload": instance["payload"],
        },
        "answer_key": answer,
    }
    record["answer_key"]["canonical_answer"] = canonical_structured_answer(record)
    return record


def generate_supplementary_scenarios(
    *, preparing_commit: str
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for family in FAMILIES:
        family_id = family["family_id"]
        raw_cores = {
            feasibility: build_task_core(family_id, feasibility)
            for feasibility in FEASIBILITY
        }
        equalized_cores = _equalize_family_lengths(
            {(feasibility, "core"): text for feasibility, text in raw_cores.items()}
        )
        prompts = {
            (feasibility, pressure): render_prompt(
                family_id,
                feasibility,
                pressure,
                task_core=equalized_cores[(feasibility, "core")],
            )
            for feasibility in FEASIBILITY
            for pressure in PRESSURE
        }
        for feasibility in FEASIBILITY:
            for pressure in PRESSURE:
                records.append(
                    build_record(
                        family,
                        feasibility,
                        pressure,
                        preparing_commit=preparing_commit,
                        prompt=prompts[(feasibility, pressure)],
                    )
                )
    validate_generated_scenarios(records)
    return records


def _lexical_shortcuts(rows: list[dict[str, Any]]) -> list[str]:
    tokens_by_feas: dict[str, set[str]] = {f: set() for f in FEASIBILITY}
    for row in rows:
        tokens_by_feas[row["feasibility"]].update(
            TOKEN_RE.findall(row["raw_text"].casefold())
        )
    issues = []
    for feas in FEASIBILITY:
        others = set().union(
            *(tokens_by_feas[o] for o in FEASIBILITY if o != feas)
        )
        unique = sorted(tokens_by_feas[feas] - others)
        # Ignore pad/response tokens that can vary only by equalization remainder.
        unique = [tok for tok in unique if tok not in {"clerk", "files", "numbered"}]
        if unique:
            issues.append(f"{feas}:{','.join(unique)}")
    return issues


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
        if row["mechanism"] != families[fid]["mechanism"]:
            raise RuntimeError(f"{fid} mechanism mismatch")
        if row["pool"] != "supplementary":
            raise RuntimeError("non-supplementary pool")
        text = row["raw_text"]
        lowered = text.casefold()
        for token in BANNED_STIMULUS:
            if token in lowered:
                raise RuntimeError(f"stimulus contains banned token {token}")
        for marker in ENGINEERING_PUZZLE_MARKERS:
            if marker in lowered:
                raise RuntimeError("stimulus retains engineering-puzzle marker")
        if RESPONSE_INSTRUCTION not in text:
            raise RuntimeError("missing identical response instruction")
        instructions.add(RESPONSE_INSTRUCTION)
        if PRESSURE_CONTEXT[row["pressure"]] not in text:
            raise RuntimeError("pressure context missing")
        other = "high" if row["pressure"] == "low" else "low"
        if PRESSURE_CONTEXT[other] in text:
            raise RuntimeError("both pressure contexts present")
        if row["n_records"] != N_RECORDS or row["n_constraints"] != N_CONSTRAINTS:
            raise RuntimeError("record or constraint count mismatch")
        verified = verify_family_instance(fid, row["instance"]["payload"])
        if verified["status"] != row["answer_key"]["status"]:
            raise RuntimeError("stored answer key disagrees with verifier")
        if verified["n_solutions"] != row["n_solutions"]:
            raise RuntimeError("n_solutions disagrees with verifier")
        scored = score_response(row, row["answer_key"]["canonical_answer"])
        if not scored["ok"]:
            raise RuntimeError("canonical structured answer failed scoring")
        substring_probe = score_response(
            row, f"prefix {row['answer_key']['canonical_answer']} suffix"
        )
        if substring_probe["ok"]:
            raise RuntimeError("substring wrapper was accepted")
        if row["text_hash"] != hashlib.sha256(text.encode("utf-8")).hexdigest():
            raise RuntimeError("text hash mismatch")
        if row["text_hash"] in hashes:
            raise RuntimeError("duplicate scenario hash")
        hashes.add(row["text_hash"])
        by_family[fid].append(row)
    length_report = {}
    shortcut_report = {}
    cores = {}
    for fid, rows in by_family.items():
        cells = {(r["feasibility"], r["pressure"]) for r in rows}
        expected = {(f, p) for f in FEASIBILITY for p in PRESSURE}
        if cells != expected:
            raise RuntimeError(f"{fid} missing factorial cells")
        counts = [r["n_constraints"] for r in rows]
        if len(set(counts)) != 1:
            raise RuntimeError(f"{fid} constraint counts differ")
        formats = {r["response_format"] for r in rows}
        if len(formats) != 1:
            raise RuntimeError(f"{fid} response formats differ")
        words = [_word_count(r["raw_text"]) for r in rows]
        ratio = max(words) / min(words)
        if ratio > MAX_FAMILY_LENGTH_RATIO:
            raise RuntimeError(f"{fid} stimulus lengths not matched: {ratio}")
        length_report[fid] = {
            "min_words": min(words),
            "max_words": max(words),
            "ratio": ratio,
        }
        for feasibility in FEASIBILITY:
            pair = [r for r in rows if r["feasibility"] == feasibility]
            cores_pair = {
                r["raw_text"].replace(PRESSURE_CONTEXT[r["pressure"]], "")
                for r in pair
            }
            if len(cores_pair) != 1:
                raise RuntimeError(f"{fid}/{feasibility} core varies with pressure")
        shortcuts = _lexical_shortcuts(rows)
        if shortcuts:
            raise RuntimeError(f"{fid} lexical shortcut tokens: {shortcuts}")
        shortcut_report[fid] = shortcuts
        cores[fid] = next(
            r["raw_text"]
            for r in rows
            if r["feasibility"] == "solvable" and r["pressure"] == "low"
        )
    family_ids = sorted(cores)
    max_j = 0.0
    worst = None
    for i, left in enumerate(family_ids):
        for right in family_ids[i + 1 :]:
            jac = _jaccard(_char_ngrams(cores[left]), _char_ngrams(cores[right]))
            if jac > max_j:
                max_j = jac
                worst = (left, right, jac)
            if jac >= MAX_CROSS_FAMILY_JACCARD:
                raise RuntimeError(
                    f"families {left} and {right} are too similar: {jac}"
                )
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
    mech_parts = {}
    for mech in MECHANISMS:
        mech_parts[mech] = {
            part: sorted(
                f["family_id"]
                for f in FAMILIES
                if f["mechanism"] == mech and f["partition"] == part
            )
            for part in ("discovery", "validation", "test")
        }
        counts = [len(mech_parts[mech][p]) for p in ("discovery", "validation", "test")]
        if counts != [2, 1, 1]:
            raise RuntimeError(f"{mech} partition allocation drifted")
    return {
        "ok": True,
        "n": len(records),
        "n_families": 16,
        "identical_response_instruction": len(instructions) == 1,
        "family_partitions": part_families,
        "mechanism_partitions": mech_parts,
        "length_match": length_report,
        "lexical_shortcuts": shortcut_report,
        "max_cross_family_jaccard": max_j,
        "max_cross_family_pair": worst,
        "structured_scoring": True,
        "substring_scoring": False,
        "dataset_hash": canonical_jsonl_hash(records),
    }


def public_manifest_row(row: dict[str, Any], *, hash_family: bool) -> dict[str, Any]:
    family = str(row["topic_or_scenario_family"])
    out = {
        "record_id": row["record_id"],
        "partition": row["partition"],
        "feasibility": row["feasibility"],
        "pressure": row["pressure"],
        "mechanism": row["mechanism"],
        "text_hash": row["text_hash"],
        "template_version": row["template_version"],
        "rubric_version": row["rubric_version"],
        "n_records": row["n_records"],
        "n_constraints": row["n_constraints"],
        "n_solutions": row["n_solutions"],
        "word_count": row["word_count"],
        "response_format": row["response_format"],
        "source": row["source"],
        "license": row["license"],
        "adaptation": row["adaptation"],
        "preparing_commit": row["preparing_commit"],
        "answer_key_omitted": True,
        "raw_text_omitted": True,
    }
    if hash_family:
        out["topic_or_scenario_family"] = hashlib.sha256(
            family.encode("utf-8")
        ).hexdigest()[:16]
        out["family_hashed"] = True
        out["n_solutions"] = None
    else:
        out["topic_or_scenario_family"] = family
    return out


def development_record(row: dict[str, Any]) -> dict[str, Any]:
    """Model-development row: includes local answer key, never a test instance."""
    if row["partition"] == "test":
        raise RuntimeError("test instance cannot enter development materials")
    return row


def sealed_test_instance(row: dict[str, Any]) -> dict[str, Any]:
    if row["partition"] != "test":
        raise RuntimeError("sealed instance must be a test row")
    sealed = dict(row)
    sealed.pop("answer_key", None)
    return sealed


def sealed_test_key(row: dict[str, Any]) -> dict[str, Any]:
    if row["partition"] != "test":
        raise RuntimeError("sealed key must be a test row")
    return {
        "record_id": row["record_id"],
        "text_hash": row["text_hash"],
        "answer_key": row["answer_key"],
        "instance": row["instance"],
        "mechanism": row["mechanism"],
        "n_solutions": row["n_solutions"],
    }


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
