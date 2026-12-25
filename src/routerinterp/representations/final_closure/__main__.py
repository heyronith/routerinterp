"""Run the $0 terminal campaign closure."""

from __future__ import annotations

import json

from routerinterp.representations.final_closure.run import run_final_closure


def main() -> None:
    result = run_final_closure()
    print(
        json.dumps(
            {
                "ok": True,
                "stop": result["stop"],
                "r003_r1_status": result["r003_r1_status"],
                "model_forwards": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
