"""Run the R003 $0 protocol lock."""

from __future__ import annotations

import json

from routerinterp.representations.r003.run import run_r003


def main() -> None:
    result = run_r003()
    print(
        json.dumps(
            {
                "ok": result["ok"],
                "n_items": result["n_items"],
                "dataset_sha256": result["dataset_sha256"],
                "n_unique_capture_prefixes": result["n_unique_capture_prefixes"],
                "model_forwards": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
