"""Select a deterministic subset of short test files for fast validation.

A test file is included when its total historical duration is at most one
second. Files are selected as whole files so tests inside a file keep their
original order. The full suite remains the responsibility of full validation.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DURATIONS = ROOT / ".github" / "ci" / "test_durations.json"
MAX_FILE_SECONDS = 1.0


def select_files(
    durations: dict[str, float], limit: float = MAX_FILE_SECONDS
) -> list[str]:
    totals: dict[str, float] = defaultdict(float)
    for node_id, seconds in durations.items():
        totals[node_id.split("::", 1)[0]] += float(seconds)
    selected = []
    for path, seconds in sorted(totals.items()):
        if seconds <= limit and (ROOT / path).is_file():
            selected.append(path)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(DURATIONS.read_text(encoding="utf-8"))
    files = select_files(payload["durations"])
    if not files:
        raise SystemExit("fast validation subset is empty")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(files) + "\n", encoding="utf-8")
    print(f"fast validation subset: {len(files)} test files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
