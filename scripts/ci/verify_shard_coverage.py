"""Verify that full-suite shards assign every collected test exactly once."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def collect(args: list[str], output: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "-o",
        "addopts=",
        "-q",
        "-p",
        "pytest_shards",
        "--ci-shard-manifest",
        str(output),
        *args,
    ]
    pythonpath = os.pathsep.join(
        [str(ROOT / "scripts" / "ci"), str(ROOT / "src"), str(ROOT)]
    )
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        raise SystemExit(f"collection failed with exit code {completed.returncode}")
    return [
        line.strip()
        for line in completed.stdout.splitlines()
        if line.startswith("tests/") and "::" in line
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("shard-coverage.json"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("shard-manifests"))
    args = parser.parse_args()

    manifest_dir = args.manifest_dir
    manifest_dir.mkdir(parents=True, exist_ok=True)
    full_manifest = manifest_dir / "assignment.json"
    full = collect(["--ci-shards", str(args.shards)], full_manifest)
    assignment = json.loads(full_manifest.read_text(encoding="utf-8"))

    executed: list[str] = []
    shard_counts: dict[str, int] = {}
    for shard in range(1, args.shards + 1):
        selected = collect(
            ["--ci-shards", str(args.shards), "--ci-shard", str(shard)],
            manifest_dir / f"shard-{shard}-assignment.json",
        )
        expected = assignment["shards"][shard - 1]["tests"]
        if selected != expected:
            raise SystemExit(
                f"shard {shard} selection differs from the recorded assignment"
            )
        shard_counts[str(shard)] = len(selected)
        executed.extend(selected)

    counts = Counter(executed)
    full_set = set(full)
    duplicates = sorted(node_id for node_id, count in counts.items() if count > 1)
    missing = sorted(full_set - set(executed))
    unexpected = sorted(set(executed) - full_set)
    report = {
        "ok": not duplicates
        and not missing
        and not unexpected
        and len(executed) == len(full)
        and len(full_set) == len(full),
        "shard_count": args.shards,
        "collected_test_count": len(full),
        "assigned_execution_count": len(executed),
        "unique_assigned_test_count": len(counts),
        "shard_test_counts": shard_counts,
        "shard_estimated_seconds": {
            str(shard["shard"]): shard["estimated_seconds"]
            for shard in assignment["shards"]
        },
        "historical_duration_count": assignment["historical_duration_count"],
        "duplicates": duplicates,
        "missing": missing,
        "unexpected": unexpected,
        "commit_sha": assignment.get("commit_sha"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {
        key: value
        for key, value in report.items()
        if key not in {"duplicates", "missing", "unexpected"}
    }
    print(json.dumps(summary, indent=2))
    if not report["ok"]:
        problems = {
            "duplicates": duplicates,
            "missing": missing,
            "unexpected": unexpected,
        }
        print(json.dumps(problems, indent=2))
        return 1
    print("every collected test is assigned to exactly one shard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
