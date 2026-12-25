"""Run R002 $0 generation, audit, and T017-R1 documentary corrections."""

from __future__ import annotations

import json

from routerinterp.representations.r002.run import run_r002


def main() -> None:
    result = run_r002()
    print(
        json.dumps(
            {
                "ok": result["ok"],
                "identifiable": result["identifiable"],
                "n_items": result["n_items"],
                "paid_execution": False,
                "model_forwards": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
