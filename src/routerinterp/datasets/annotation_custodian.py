"""Independent custodian workflow for sealed test annotations (T009-B-R1).

Model-development CLIs cannot import or score test ratings. Custodian
outputs stay under a separate local directory and are not written into
model-development evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

from routerinterp.datasets.annotation import (
    RatingValidationError,
    load_ratings_csv,
    score_ratings,
)
from routerinterp.datasets.paths import prepared_root, repo_root

CUSTODIAN_ENV = "ROUTERINTERP_ANNOTATION_CUSTODIAN"


class CustodianSealedError(RuntimeError):
    """Raised when the custodian workflow is requested without authorization."""


def require_custodian() -> None:
    if os.environ.get(CUSTODIAN_ENV) != "1":
        raise CustodianSealedError(
            "sealed test annotation requires the independent custodian workflow"
        )


def custodian_root(base: Path | None = None) -> Path:
    root = (base or prepared_root() / "annotation") / "custodian"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _test_dir(base: Path | None = None) -> Path:
    return (base or prepared_root() / "annotation") / "test_sealed"


def _load_test_key(base: Path | None = None) -> dict[str, dict[str, str]]:
    path = _test_dir(base) / "source_key.json"
    return json.loads(path.read_text(encoding="utf-8"))


def import_test_ratings(
    *,
    rater_id: str,
    csv_path: Path,
    replace: bool = False,
    annotation_root: Path | None = None,
) -> dict[str, Any]:
    require_custodian()
    if rater_id not in {"a", "b"}:
        raise RatingValidationError("rater_id must be a or b")
    key = _load_test_key(annotation_root)
    parsed = load_ratings_csv(
        csv_path, expected_ids=set(key), rater_id=rater_id
    )
    dest = custodian_root(annotation_root) / f"ratings_rater_{rater_id}.csv"
    if dest.is_file() and not replace:
        with dest.open(encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
        if any((row.get("label") or "").strip() for row in existing):
            raise RatingValidationError(
                "custodian ratings already present; refuse overwrite"
            )
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_id", "rater_id", "label"])
        for blind_id in sorted(parsed):
            writer.writerow([blind_id, rater_id, parsed[blind_id]])
    return {
        "ok": True,
        "split": "test",
        "role": "custodian",
        "rater_id": rater_id,
        "n": len(parsed),
        "model_development_access": False,
        "destination": (
            str(dest.relative_to(repo_root()))
            if dest.is_relative_to(repo_root())
            else str(dest)
        ),
        "ratings_fabricated": False,
    }


def score_test_ratings(*, annotation_root: Path | None = None) -> dict[str, Any]:
    require_custodian()
    key = _load_test_key(annotation_root)
    folder = custodian_root(annotation_root)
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
    scored["split"] = "test"
    scored["role"] = "custodian"
    scored["model_development_access"] = False
    scored["test_text_omitted"] = True
    out = folder / "test_scores.json"
    out.write_text(json.dumps(scored, indent=2, sort_keys=True) + "\n")
    return {
        "ok": True,
        "split": "test",
        "role": "custodian",
        "n_scored": scored["n_scored"],
        "scores_written_to_custodian_store": True,
        "model_development_access": False,
        "committed_to_model_development_evidence": False,
    }


def custodian_status(*, annotation_root: Path | None = None) -> dict[str, Any]:
    require_custodian()
    folder = custodian_root(annotation_root)
    scores = folder / "test_scores.json"
    return {
        "role": "custodian",
        "test_scores_present": scores.is_file(),
        "model_development_access": False,
        "scores_path_local_only": True,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Custodian import/score for sealed test annotations."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import-test-ratings")
    imp.add_argument("--rater", required=True)
    imp.add_argument("--csv", required=True)
    imp.add_argument("--replace", action="store_true")
    sub.add_parser("score-test")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    if args.command == "import-test-ratings":
        result = import_test_ratings(
            rater_id=args.rater,
            csv_path=Path(args.csv),
            replace=args.replace,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.command == "score-test":
        print(json.dumps(score_test_ratings(), indent=2, sort_keys=True))
        return
    print(json.dumps(custodian_status(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
