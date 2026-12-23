"""Executable campaign entry point. Paid launch remains fail-closed."""

from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path

from routerinterp.representations.ipr03_integration.orchestrator import execute_campaign


def main() -> None:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        os.setsid()
    except OSError:
        # Already a session leader, or the launcher already detached us.
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--pid-file", type=Path)
    args = parser.parse_args()
    if args.pid_file is not None:
        args.pid_file.parent.mkdir(parents=True, exist_ok=True)
        args.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    state = execute_campaign(args.state_dir)
    print(json.dumps(state, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
