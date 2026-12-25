"""Run the T017 archived-evidence synthesis."""

from __future__ import annotations

import json

from routerinterp.representations.t017.synthesis import run_t017_synthesis


def main() -> None:
    result = run_t017_synthesis()
    print(json.dumps({"ok": result["ok"], "n_prompts": result["n_prompts"]}, indent=2))


if __name__ == "__main__":
    main()
