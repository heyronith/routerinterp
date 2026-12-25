"""Run the R003-R1 $0 protocol lock."""

from __future__ import annotations

import json

from routerinterp.representations.r003_r1.run import run_r003_r1


def main() -> None:
    result = run_r003_r1()
    print(
        json.dumps(
            {
                "ok": result["ok"],
                "n_items": result["n_items"],
                "dataset_sha256": result["dataset_sha256"],
                "model_forwards": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
