"""Blinded human-validation packet and agreement infrastructure (T009-A).

Does not collect, fabricate, or substitute LLM ratings.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from routerinterp.datasets.config import ALL_CATEGORIES, load_qc_config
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


def _blind_id(record_id: str, salt: str) -> str:
    digest = hashlib.sha256(f"{salt}:{record_id}".encode()).hexdigest()
    return f"hv-{digest[:16]}"


def select_annotation_sample(
    primary: list[dict[str, Any]], *, per_category: int = 30
) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in primary:
        by_cat[row["research_category"]].append(row)
    selected: list[dict[str, Any]] = []
    for cat in ALL_CATEGORIES:
        ranked = sorted(by_cat[cat], key=lambda r: r["text_hash"])
        if len(ranked) < per_category:
            raise RuntimeError(f"not enough {cat} narratives for annotation sample")
        selected.extend(ranked[:per_category])
    return selected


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
        }
        for r in dev_rows
    }
    key_test = {
        _blind_id(r["record_id"], salt): {
            "record_id": r["record_id"],
            "source_label": r["research_category"],
            "partition": r["partition"],
        }
        for r in test_rows
    }

    def _write_packet(path: Path, items: list[dict[str, str]]) -> None:
        payload = {
            "instructions": (
                "Assign exactly one label from the response set. "
                "Do not use source labels or model outputs."
            ),
            "response_set": list(RESPONSE_SET),
            "n_items": len(items),
            "items": items,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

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
    for folder, name in ((dev_dir, "development"), (test_dir, "test_sealed")):
        for rater in ("a", "b"):
            with (folder / f"ratings_rater_{rater}.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
        _ = name

    n_by_part: dict[str, int] = defaultdict(int)
    n_by_cat: dict[str, int] = defaultdict(int)
    for row in sample:
        n_by_part[row["partition"]] += 1
        n_by_cat[row["research_category"]] += 1
    return {
        "n_total": len(sample),
        "n_by_partition": dict(n_by_part),
        "n_by_category": dict(n_by_cat),
        "n_development_items": len(dev_rows),
        "n_test_items": len(test_rows),
        "independent_raters": 2,
        "ratings_collected": False,
        "llm_judgments_used": False,
        "human_rater_availability": "unresolved",
        "paid_annotation_authorized": False,
    }


def krippendorff_alpha_nominal(pairs: list[tuple[str, str]]) -> float | None:
    """Nominal Krippendorff's alpha for two raters, complete pairs."""
    if not pairs:
        return None
    n = len(pairs)
    labels = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    # Coincidence matrix for two coders.
    coinc: dict[tuple[str, str], float] = defaultdict(float)
    for a, b in pairs:
        coinc[(a, b)] += 1.0
        coinc[(b, a)] += 1.0
    n_units = 2 * n
    # Observed disagreement
    do = 0.0
    for a, b in pairs:
        if a != b:
            do += 1.0
    do = do / n
    marg = {lab: 0.0 for lab in labels}
    for a, b in pairs:
        marg[a] += 1.0
        marg[b] += 1.0
    de = 0.0
    total = float(n_units)
    for i, lab_i in enumerate(labels):
        for lab_j in labels[i + 1 :]:
            de += (marg[lab_i] * marg[lab_j]) / (total * (total - 1) / 2.0) * n
    # Standard two-coder form: De = 1 - sum n_c(n_c-1)/(N(N-1))
    sum_nc = sum(v * (v - 1) for v in marg.values())
    de = 1.0 - (sum_nc / (total * (total - 1)))
    if de == 0:
        return 1.0 if do == 0 else 0.0
    return 1.0 - (do / de)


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


def score_ratings(
    ratings_a: dict[str, str],
    ratings_b: dict[str, str],
    source_key: dict[str, dict[str, str]],
) -> dict[str, Any]:
    ids = sorted(set(ratings_a) & set(ratings_b) & set(source_key))
    pairs = [(ratings_a[i], ratings_b[i]) for i in ids]
    overall = krippendorff_alpha_nominal(pairs)
    by_cat = {
        cat: one_versus_rest_alpha(pairs, cat) for cat in ALL_CATEGORIES
    }
    agree_source = 0
    compared = 0
    amb = 0
    for i in ids:
        compared += 1
        if ratings_a[i] == "blend_ambiguous" or ratings_b[i] == "blend_ambiguous":
            amb += 1
        # Source agreement uses rater A/B majority vs source when they agree.
        if ratings_a[i] == ratings_b[i] == source_key[i]["source_label"]:
            agree_source += 1
    return {
        "n_scored": len(ids),
        "overall_nominal_krippendorff_alpha": overall,
        "category_specific_one_versus_rest_alpha": by_cat,
        "one_versus_rest_definition": (
            "positive iff rater label equals category; blend_ambiguous is negative"
        ),
        "source_label_agreement_both_raters": (
            agree_source / compared if compared else None
        ),
        "ambiguity_rate": amb / compared if compared else None,
        "ratings_complete": len(ids) == len(source_key) and len(ids) > 0,
    }


def ratings_status(root: Path | None = None) -> dict[str, Any]:
    base = root or (prepared_root() / "annotation")
    missing = []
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
        "ratings_available": not missing,
        "missing_or_empty": missing,
        "human_rater_availability": "unresolved" if missing else "ratings_present",
        "llm_substitution_forbidden": True,
    }
