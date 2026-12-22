"""Executable campaign entry point. Paid launch remains fail-closed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from routerinterp.representations.ipr03_integration.orchestrator import execute_campaign


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args()
    state = execute_campaign(args.state_dir)
    print(json.dumps(state, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
