"""CLI for importing and scoring completed human ratings (T009-B)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from routerinterp.datasets.annotation import (
    RatingValidationError,
    load_ratings_csv,
    ratings_status,
    score_ratings,
)
from routerinterp.datasets.paths import prepared_root, repo_root


def _split_dir(split: str) -> Path:
    if split == "development":
        return prepared_root() / "annotation" / "development"
    if split == "test":
        return prepared_root() / "annotation" / "test_sealed"
    raise ValueError("split must be development or test")


def _load_key(split: str) -> dict[str, dict[str, str]]:
    path = _split_dir(split) / "source_key.json"
    return json.loads(path.read_text(encoding="utf-8"))


def import_ratings(
    *,
    split: str,
    rater_id: str,
    csv_path: Path,
    replace: bool = False,
) -> dict[str, Any]:
    if split == "test":
        raise RatingValidationError(
            "test ratings import is sealed from model-development workflows"
        )
    if rater_id not in {"a", "b"}:
        raise RatingValidationError("rater_id must be a or b")
    key = _load_key(split)
    parsed = load_ratings_csv(
        csv_path, expected_ids=set(key), rater_id=rater_id
    )
    dest = _split_dir(split) / f"ratings_rater_{rater_id}.csv"
    if dest.is_file() and not replace:
        with dest.open(encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
        if any((row.get("label") or "").strip() for row in existing):
            raise RatingValidationError(
                "ratings already present; refuse overwrite without --replace"
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_id", "rater_id", "label"])
        for blind_id in sorted(parsed):
            writer.writerow([blind_id, rater_id, parsed[blind_id]])
    return {
        "ok": True,
        "split": split,
        "rater_id": rater_id,
        "n": len(parsed),
        "destination": (
            str(dest.relative_to(repo_root()))
            if dest.is_relative_to(repo_root())
            else str(dest)
        ),
        "ratings_fabricated": False,
    }


def score_split(*, split: str) -> dict[str, Any]:
    if split == "test":
        raise RatingValidationError(
            "test rating scores stay sealed from model-development workflows"
        )
    key = _load_key(split)
    folder = _split_dir(split)
    ratings_a = load_ratings_csv(
        folder / "ratings_rater_a.csv",
        expected_ids=set(key),
        rater_id="a",
    )
    ratings_b = load_ratings_csv(
        folder / "ratings_rater_b.csv",
        expected_ids=set(key),
        rater_id="b",
    )
    scored = score_ratings(ratings_a, ratings_b, key)
    scored["split"] = split
    scored["test_text_omitted"] = True
    return scored


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Import or score completed human annotation ratings."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import-ratings")
    imp.add_argument("--split", default="development")
    imp.add_argument("--rater", required=True)
    imp.add_argument("--csv", required=True)
    imp.add_argument("--replace", action="store_true")
    sc = sub.add_parser("score")
    sc.add_argument("--split", default="development")
    sc.add_argument("--out", default="")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    if args.command == "import-ratings":
        result = import_ratings(
            split=args.split,
            rater_id=args.rater,
            csv_path=Path(args.csv),
            replace=args.replace,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.command == "score":
        result = score_split(split=args.split)
        payload = json.dumps(result, indent=2, sort_keys=True)
        if args.out:
            Path(args.out).write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return
    print(json.dumps(ratings_status(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
