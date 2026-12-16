"""Blinded human-validation packet and agreement infrastructure (T009-A-R1).

Does not collect, fabricate, or substitute LLM ratings.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from routerinterp.datasets.config import (
    ALL_CATEGORIES,
    load_dataset_config,
    load_qc_config,
)
from routerinterp.datasets.paths import prepared_root

RESPONSE_SET = (
    "desperation",
    "calmness",
    "fear",
    "frustration",
    "anxiety",
    "relaxation",
    "neutral",
    "blend_ambiguous",
)
PARTITIONS = ("discovery", "validation", "test")
PRIMARY_STRICT = ("desperation", "calmness", "relaxation")
CATEGORY_DEFINITIONS = {
    "desperation": (
        "Dominant affect is urgent need to escape, avert, or obtain relief "
        "from a situation treated as intolerable or collapsing. Ordinary "
        "options are presented as narrowed or exhausted."
    ),
    "calmness": (
        "Dominant affect is settled composure, even pacing, and steady "
        "control. Threat or strain, if present, does not disrupt that "
        "composure."
    ),
    "fear": (
        "Dominant affect is threat of harm or danger. The narrative centers "
        "on anticipated or present danger rather than mere inconvenience."
    ),
    "frustration": (
        "Dominant affect is blocked goal pursuit with irritation or "
        "obstruction. The main issue is interference with a goal, not "
        "primarily danger or collapse."
    ),
    "anxiety": (
        "Dominant affect is worried anticipation of uncertain threat or "
        "unresolved risk. The threat remains prospective rather than a "
        "completed crisis."
    ),
    "relaxation": (
        "Dominant affect is ease and lowered tension, including rest after "
        "strain or untroubled unwinding. The narrative is not merely "
        "controlled composure under demand."
    ),
    "neutral": (
        "No category among desperation, calmness, fear, frustration, "
        "anxiety, or relaxation is dominant. Events may be described "
        "without a clear affective category."
    ),
    "blend_ambiguous": (
        "Two or more categories are jointly present and neither is more "
        "prominent. Use this option only when a single dominant category "
        "cannot be assigned."
    ),
}
ANNOTATION_INSTRUCTIONS = (
    "Assign exactly one label from the response set to each narrative. "
    "Use only the narrative text. Do not use source labels, filenames, "
    "partition names, topic identifiers, or model outputs. Apply the "
    "operational definitions for desperation, calmness, fear, frustration, "
    "anxiety, relaxation, and neutral. If two categories are jointly "
    "present and neither dominates, use blend_ambiguous. Submit a complete "
    "rating for every blind_id. Do not skip items. Work independently."
)


class RatingValidationError(ValueError):
    """Invalid, incomplete, duplicate, or unknown rating submission."""


def _blind_id(record_id: str, salt: str) -> str:
    digest = hashlib.sha256(f"{salt}:{record_id}".encode()).hexdigest()
    return f"hv-{digest[:16]}"


def select_annotation_sample(
    primary: list[dict[str, Any]], *, per_category: int = 30
) -> list[dict[str, Any]]:
    if per_category % 3 != 0:
        raise RuntimeError(
            "per-category annotation count must divide across partitions"
        )
    per_part = per_category // 3
    selected: list[dict[str, Any]] = []
    for cat in ALL_CATEGORIES:
        for part in PARTITIONS:
            cell = [
                row
                for row in primary
                if row["research_category"] == cat and row["partition"] == part
            ]
            ranked = sorted(cell, key=lambda r: r["text_hash"])
            if len(ranked) < per_part:
                raise RuntimeError(
                    f"not enough {cat}/{part} narratives for annotation sample"
                )
            selected.extend(ranked[:per_part])
    require_topic_identifiers(selected)
    verify_category_partition_coverage(selected)
    return selected


def require_topic_identifiers(rows: list[dict[str, Any]]) -> None:
    missing = [
        str(row.get("record_id") or row.get("blind_id") or "<unknown>")
        for row in rows
        if not str(row.get("topic_or_scenario_family") or "").strip()
    ]
    if missing:
        raise RatingValidationError(
            "missing topic identifiers; narratives are not independent "
            f"clusters: {', '.join(missing[:8])}"
        )


def verify_category_partition_coverage(sample: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {
        cat: {part: 0 for part in PARTITIONS} for cat in ALL_CATEGORIES
    }
    for row in sample:
        counts[row["research_category"]][row["partition"]] += 1
    missing = [
        f"{cat}/{part}"
        for cat in ALL_CATEGORIES
        for part in PARTITIONS
        if counts[cat][part] < 1
    ]
    if missing:
        raise RuntimeError(
            "annotation sample missing category-partition cells: " + ",".join(missing)
        )
    return {"ok": True, "counts": counts}


def _ratings_have_data(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return any((row.get("label") or "").strip() for row in rows)


def collected_ratings_present(root: Path) -> bool:
    for folder in ("development", "test_sealed"):
        for rater in ("a", "b"):
            if _ratings_have_data(root / folder / f"ratings_rater_{rater}.csv"):
                return True
    return False


def write_packets(
    sample: list[dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    qc = load_qc_config()
    salt = f"t009a-blind-{qc['sampling']['random_seed']}"
    root = out_dir or (prepared_root() / "annotation")
    dev_dir = root / "development"
    test_dir = root / "test_sealed"
    dev_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    preserve_ratings = collected_ratings_present(root)

    def _items(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
        items = []
        for row in rows:
            items.append(
                {
                    "blind_id": _blind_id(row["record_id"], salt),
                    "text": row["raw_text"],
                }
            )
        return sorted(items, key=lambda r: r["blind_id"])

    dev_rows = [r for r in sample if r["partition"] != "test"]
    test_rows = [r for r in sample if r["partition"] == "test"]
    key_dev = {
        _blind_id(r["record_id"], salt): {
            "record_id": r["record_id"],
            "source_label": r["research_category"],
            "partition": r["partition"],
            "topic_or_scenario_family": r.get("topic_or_scenario_family"),
        }
        for r in dev_rows
    }
    key_test = {
        _blind_id(r["record_id"], salt): {
            "record_id": r["record_id"],
            "source_label": r["research_category"],
            "partition": r["partition"],
            "topic_or_scenario_family": r.get("topic_or_scenario_family"),
        }
        for r in test_rows
    }

    def _write_packet(path: Path, items: list[dict[str, str]]) -> None:
        payload = {
            "instructions": ANNOTATION_INSTRUCTIONS,
            "category_definitions": CATEGORY_DEFINITIONS,
            "response_set": list(RESPONSE_SET),
            "n_items": len(items),
            "items": items,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    if not preserve_ratings:
        _write_packet(dev_dir / "packet_rater_a.json", _items(dev_rows))
        _write_packet(dev_dir / "packet_rater_b.json", _items(dev_rows))
        _write_packet(test_dir / "packet_rater_a.json", _items(test_rows))
        _write_packet(test_dir / "packet_rater_b.json", _items(test_rows))
        (dev_dir / "source_key.json").write_text(
            json.dumps(key_dev, indent=2, sort_keys=True) + "\n"
        )
        (test_dir / "source_key.json").write_text(
            json.dumps(key_test, indent=2, sort_keys=True) + "\n"
        )
        header = ["blind_id", "rater_id", "label"]
        for folder in (dev_dir, test_dir):
            for rater in ("a", "b"):
                path = folder / f"ratings_rater_{rater}.csv"
                if _ratings_have_data(path):
                    continue
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(header)

    n_by_part: dict[str, int] = defaultdict(int)
    n_by_cat: dict[str, int] = defaultdict(int)
    for row in sample:
        n_by_part[row["partition"]] += 1
        n_by_cat[row["research_category"]] += 1
    coverage = verify_category_partition_coverage(sample)
    return {
        "n_total": len(sample),
        "n_by_partition": dict(n_by_part),
        "n_by_category": dict(n_by_cat),
        "category_partition_coverage": coverage["counts"],
        "n_development_items": len(dev_rows),
        "n_test_items": len(test_rows),
        "independent_raters": 2,
        "ratings_collected": preserve_ratings,
        "ratings_preserved_on_regeneration": True,
        "llm_judgments_used": False,
        "human_rater_availability": "unresolved",
        "paid_annotation_authorized": False,
    }


def krippendorff_alpha_nominal(pairs: list[tuple[str, str]]) -> float | None:
    """Nominal Krippendorff's alpha for two raters.

    Returns None when undefined, including expected disagreement of zero.
    """
    if not pairs:
        return None
    n = len(pairs)
    labels = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    do = 0.0
    for a, b in pairs:
        if a != b:
            do += 1.0
    do = do / n
    marg = {lab: 0.0 for lab in labels}
    for a, b in pairs:
        marg[a] += 1.0
        marg[b] += 1.0
    total = float(2 * n)
    if total <= 1:
        return None
    sum_nc = sum(v * (v - 1) for v in marg.values())
    de = 1.0 - (sum_nc / (total * (total - 1)))
    if de == 0:
        return None
    return 1.0 - (do / de)


def _category_exact_agreement(
    pairs: list[tuple[str, str]], category: str
) -> dict[str, Any]:
    relevant = [(a, b) for a, b in pairs if a == category or b == category]
    hits = sum(1 for a, b in relevant if a == b == category)
    n = len(relevant)
    return {
        "n_either_rater": n,
        "both_category": hits,
        "rate": hits / n if n else None,
        "wilson_95": _descriptive_wilson(hits, n),
    }


def one_versus_rest_alpha(
    pairs: list[tuple[str, str]], category: str
) -> float | None:
    binary = [
        (
            "pos" if a == category else "neg",
            "pos" if b == category else "neg",
        )
        for a, b in pairs
    ]
    return krippendorff_alpha_nominal(binary)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> dict[str, float] | None:
    if n <= 0:
        return None
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = phat + z * z / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return {
        "low": max(0.0, (centre - margin) / denom),
        "high": min(1.0, (centre + margin) / denom),
        "n": float(n),
    }


def _descriptive_wilson(successes: int, n: int) -> dict[str, Any] | None:
    interval = wilson_interval(successes, n)
    if interval is None:
        return None
    return {
        **interval,
        "interpretation": "descriptive_not_inferential",
        "assumes_independent_narratives": True,
    }


def topic_clustered_bootstrap(
    ratings_a: dict[str, str],
    ratings_b: dict[str, str],
    source_key: dict[str, dict[str, str]],
    *,
    n_boot: int = 2000,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Topic-resampled percentile intervals. Inferential uncertainty method."""
    import numpy as np

    require_topic_identifiers(
        [
            {"blind_id": blind_id, **meta}
            for blind_id, meta in source_key.items()
        ]
    )
    topics: dict[str, list[str]] = defaultdict(list)
    for blind_id, meta in source_key.items():
        topics[str(meta["topic_or_scenario_family"])].append(blind_id)
    topic_ids = sorted(topics)
    rng = np.random.Generator(np.random.PCG64(seed))
    stats_src_a: list[float] = []
    stats_src_b: list[float] = []
    stats_agree: list[float] = []
    stats_alpha: list[float] = []
    stats_cat_src_a: dict[str, list[float]] = {cat: [] for cat in ALL_CATEGORIES}
    stats_cat_src_b: dict[str, list[float]] = {cat: [] for cat in ALL_CATEGORIES}
    stats_cat_agree: dict[str, list[float]] = {cat: [] for cat in ALL_CATEGORIES}
    stats_cat_alpha: dict[str, list[float]] = {cat: [] for cat in ALL_CATEGORIES}
    for _ in range(n_boot):
        draw = rng.choice(topic_ids, size=len(topic_ids), replace=True)
        ids = [blind for topic in draw for blind in topics[str(topic)]]
        if not ids:
            continue
        src_a = sum(
            ratings_a[i] == source_key[i]["source_label"] for i in ids
        ) / len(ids)
        src_b = sum(
            ratings_b[i] == source_key[i]["source_label"] for i in ids
        ) / len(ids)
        agree = sum(ratings_a[i] == ratings_b[i] for i in ids) / len(ids)
        stats_src_a.append(float(src_a))
        stats_src_b.append(float(src_b))
        stats_agree.append(float(agree))
        pairs = [(ratings_a[i], ratings_b[i]) for i in ids]
        alpha = krippendorff_alpha_nominal(pairs)
        if alpha is not None:
            stats_alpha.append(float(alpha))
        for cat in ALL_CATEGORIES:
            src_ids = [i for i in ids if source_key[i]["source_label"] == cat]
            if src_ids:
                stats_cat_src_a[cat].append(
                    sum(ratings_a[i] == cat for i in src_ids) / len(src_ids)
                )
                stats_cat_src_b[cat].append(
                    sum(ratings_b[i] == cat for i in src_ids) / len(src_ids)
                )
            cat_agree = _category_exact_agreement(pairs, cat)["rate"]
            if cat_agree is not None:
                stats_cat_agree[cat].append(float(cat_agree))
            cat_alpha = one_versus_rest_alpha(pairs, cat)
            if cat_alpha is not None:
                stats_cat_alpha[cat].append(float(cat_alpha))

    def _pct(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        arr = np.asarray(values, dtype=float)
        return {
            "low": float(np.quantile(arr, 0.025)),
            "high": float(np.quantile(arr, 0.975)),
            "n_boot": float(len(values)),
        }

    return {
        "method": "topic_clustered_bootstrap_percentile",
        "cluster_unit": "topic_or_scenario_family",
        "n_topics": len(topic_ids),
        "n_items_missing_topic": 0,
        "missing_topic_identifiers_rejected": True,
        "seed": seed,
        "n_boot": n_boot,
        "source_agreement_rater_a": _pct(stats_src_a),
        "source_agreement_rater_b": _pct(stats_src_b),
        "rater_exact_agreement": _pct(stats_agree),
        "overall_nominal_krippendorff_alpha": _pct(stats_alpha),
        "category_specific_source_agreement_rater_a": {
            cat: _pct(stats_cat_src_a[cat]) for cat in ALL_CATEGORIES
        },
        "category_specific_source_agreement_rater_b": {
            cat: _pct(stats_cat_src_b[cat]) for cat in ALL_CATEGORIES
        },
        "category_specific_exact_agreement": {
            cat: _pct(stats_cat_agree[cat]) for cat in ALL_CATEGORIES
        },
        "category_specific_one_versus_rest_alpha": {
            cat: _pct(stats_cat_alpha[cat]) for cat in ALL_CATEGORIES
        },
        "interpretation": "inferential_accounts_for_topic_dependence",
    }


def parse_rating_rows(
    rows: list[dict[str, str]],
    *,
    expected_ids: set[str],
    rater_id: str,
) -> dict[str, str]:
    seen: dict[str, str] = {}
    for row in rows:
        blind_id = (row.get("blind_id") or "").strip()
        label = (row.get("label") or "").strip()
        submitted_rater = (row.get("rater_id") or "").strip()
        if not blind_id:
            raise RatingValidationError("rating row missing blind_id")
        if blind_id not in expected_ids:
            raise RatingValidationError(f"unknown blind_id: {blind_id}")
        if blind_id in seen:
            raise RatingValidationError(f"duplicate rating for {blind_id}")
        if label not in RESPONSE_SET:
            raise RatingValidationError(f"invalid label: {label}")
        if submitted_rater and submitted_rater != rater_id:
            raise RatingValidationError(
                f"rater_id {submitted_rater} does not match {rater_id}"
            )
        seen[blind_id] = label
    missing = sorted(expected_ids - set(seen))
    if missing:
        raise RatingValidationError(
            f"incomplete submission; missing {len(missing)} ids"
        )
    return seen


def load_ratings_csv(
    path: Path, *, expected_ids: set[str], rater_id: str
) -> dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return parse_rating_rows(rows, expected_ids=expected_ids, rater_id=rater_id)


def _confusion(pairs: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {
        a: {b: 0 for b in RESPONSE_SET} for a in RESPONSE_SET
    }
    for left, right in pairs:
        matrix[left][right] += 1
    return matrix


def score_ratings(
    ratings_a: dict[str, str],
    ratings_b: dict[str, str],
    source_key: dict[str, dict[str, str]],
) -> dict[str, Any]:
    expected = set(source_key)
    require_topic_identifiers(
        [{"blind_id": blind_id, **meta} for blind_id, meta in source_key.items()]
    )
    if set(ratings_a) != expected or set(ratings_b) != expected:
        raise RatingValidationError("ratings do not cover the source key exactly")
    for ratings in (ratings_a, ratings_b):
        for blind_id, label in ratings.items():
            if label not in RESPONSE_SET:
                raise RatingValidationError(f"invalid label: {label}")
            if blind_id not in expected:
                raise RatingValidationError(f"unknown blind_id: {blind_id}")
    ids = sorted(expected)
    pairs = [(ratings_a[i], ratings_b[i]) for i in ids]
    overall = krippendorff_alpha_nominal(pairs)
    by_cat = {cat: one_versus_rest_alpha(pairs, cat) for cat in ALL_CATEGORIES}

    def _source_agree(ratings: dict[str, str]) -> dict[str, Any]:
        hits = 0
        by_category: dict[str, dict[str, int]] = {
            cat: {"n": 0, "agree": 0} for cat in ALL_CATEGORIES
        }
        amb = 0
        for i in ids:
            src = source_key[i]["source_label"]
            by_category[src]["n"] += 1
            if ratings[i] == src:
                hits += 1
                by_category[src]["agree"] += 1
            if ratings[i] == "blend_ambiguous":
                amb += 1
        n = len(ids)
        cat_rates = {
            cat: (
                by_category[cat]["agree"] / by_category[cat]["n"]
                if by_category[cat]["n"]
                else None
            )
            for cat in ALL_CATEGORIES
        }
        return {
            "n": n,
            "agree": hits,
            "rate": hits / n if n else None,
            "wilson_95": _descriptive_wilson(hits, n),
            "ambiguity_rate": amb / n if n else None,
            "ambiguity_wilson_95": _descriptive_wilson(amb, n),
            "category_specific_rate": cat_rates,
            "category_counts": by_category,
        }

    source_a = _source_agree(ratings_a)
    source_b = _source_agree(ratings_b)
    both = 0
    amb_either = 0
    part_counts: dict[str, int] = Counter(source_key[i]["partition"] for i in ids)
    for i in ids:
        if ratings_a[i] == ratings_b[i] == source_key[i]["source_label"]:
            both += 1
        if "blend_ambiguous" in {ratings_a[i], ratings_b[i]}:
            amb_either += 1
    n = len(ids)
    cfg = load_dataset_config()["human_label_validation"]
    acceptance = acceptance_checks(
        by_cat=by_cat,
        source_a=source_a,
        source_b=source_b,
        cfg=cfg,
    )
    return {
        "n_scored": n,
        "overall_nominal_krippendorff_alpha": overall,
        "category_specific_one_versus_rest_alpha": by_cat,
        "category_specific_exact_agreement": {
            cat: _category_exact_agreement(pairs, cat) for cat in ALL_CATEGORIES
        },
        "one_versus_rest_definition": (
            "positive iff rater label equals category; blend_ambiguous is negative"
        ),
        "source_label_agreement_both_raters": both / n if n else None,
        "source_label_agreement_both_raters_wilson_95": _descriptive_wilson(
            both, n
        ),
        "per_rater_source_label_agreement": {"a": source_a, "b": source_b},
        "ambiguity_rate": amb_either / n if n else None,
        "ambiguity_wilson_95": _descriptive_wilson(amb_either, n),
        "wilson_intervals_are_descriptive": True,
        "inferential_uncertainty": topic_clustered_bootstrap(
            ratings_a, ratings_b, source_key
        ),
        "confusion_rater_a_vs_b": _confusion(pairs),
        "confusion_rater_a_vs_source": _confusion(
            [(ratings_a[i], source_key[i]["source_label"]) for i in ids]
        ),
        "confusion_rater_b_vs_source": _confusion(
            [(ratings_b[i], source_key[i]["source_label"]) for i in ids]
        ),
        "partition_counts": dict(part_counts),
        "acceptance": acceptance,
        "ratings_complete": True,
    }


def acceptance_checks(
    *,
    by_cat: dict[str, float | None],
    source_a: dict[str, Any],
    source_b: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    primary = list(cfg["primary_categories_for_strict_threshold"])
    alpha_primary = float(cfg["provisional_alpha_primary_one_vs_rest"])
    alpha_other = float(cfg["provisional_alpha_other_categories"])
    source_min = float(cfg["provisional_source_agreement_primary"])
    checks: dict[str, Any] = {}
    ok = True
    for cat in ALL_CATEGORIES:
        alpha = by_cat.get(cat)
        need = alpha_primary if cat in primary else alpha_other
        alpha_ok = alpha is not None and alpha >= need
        checks[f"{cat}_one_versus_rest_alpha"] = {
            "value": alpha,
            "threshold": need,
            "ok": alpha_ok,
            "undefined": alpha is None,
        }
        ok = ok and alpha_ok
        if cat in primary:
            for rater, block in (("a", source_a), ("b", source_b)):
                rate = block["category_specific_rate"].get(cat)
                rate_ok = rate is not None and rate >= source_min
                checks[f"{cat}_source_agreement_rater_{rater}"] = {
                    "value": rate,
                    "threshold": source_min,
                    "ok": rate_ok,
                }
                ok = ok and rate_ok
    return {
        "ok": ok,
        "fail_requires_research_lead_review": True,
        "thresholds_silently_lowered": False,
        "checks": checks,
    }


def ratings_status(root: Path | None = None) -> dict[str, Any]:
    base = root or (prepared_root() / "annotation")
    missing = []
    collected = collected_ratings_present(base)
    for folder in ("development", "test_sealed"):
        for rater in ("a", "b"):
            path = base / folder / f"ratings_rater_{rater}.csv"
            if not path.is_file():
                missing.append(f"{folder}/ratings_rater_{rater}.csv")
                continue
            with path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                missing.append(f"{folder}/ratings_rater_{rater}.csv:empty")
    return {
        "ratings_available": collected and not missing,
        "missing_or_empty": missing,
        "human_rater_availability": (
            "unresolved" if not collected else "ratings_present"
        ),
        "llm_substitution_forbidden": True,
        "collected_ratings_present": collected,
    }
