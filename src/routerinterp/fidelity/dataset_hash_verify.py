"""Verify live dataset hashes against archived S2-D-R1 acquisition digests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import (
    acquire_arc_easy,
    acquire_hellaswag,
    load_normalized_jsonl,
    sha256_jsonl_rows,
)

ARCHIVED_DATASETS = Path("execution_records/t005s2d_r1/datasets.json")

# Pinned from execution_records/t005s2d_r1/datasets.json (immutable archive).
# Embedded so Modal remotes can validate without depending on repo_root layout.
PINNED_ARCHIVED_HS_NORMALIZED_SHA256 = (
    "10ffe00e9792ec01d6f9528374ea92e77fc5fe50eee21f2b4464db9db9cd6696"
)
PINNED_ARCHIVED_ARC_NORMALIZED_SHA256 = (
    "76484354ec2e5e63cb4536113ed31d054111be8631578aea1d0009e26413dcb5"
)
PINNED_ARCHIVED_HS_PARQUET_SHA256 = (
    "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"
)
PINNED_ARCHIVED_ARC_PARQUET_SHA256 = (
    "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"
)


def archived_acquisition_hashes(
    path: Path | None = None,
) -> dict[str, Any]:
    """Return archived digests; prefer on-disk record when present, else pins."""
    record_path = path or (repo_root() / ARCHIVED_DATASETS)
    if record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        return {
            "path": str(record_path),
            "source": "archived_file",
            "hellaswag_normalized_sha256": record["hellaswag"]["acquisition"][
                "normalized_sha256"
            ],
            "arc_easy_normalized_sha256": record["arc_easy"]["acquisition"][
                "normalized_sha256"
            ],
            "hellaswag_parquet_sha256": record["hellaswag"]["acquisition"][
                "parquet_sha256"
            ],
            "arc_easy_parquet_sha256": record["arc_easy"]["acquisition"][
                "parquet_sha256"
            ],
        }
    return {
        "path": str(record_path),
        "source": "embedded_pins",
        "hellaswag_normalized_sha256": PINNED_ARCHIVED_HS_NORMALIZED_SHA256,
        "arc_easy_normalized_sha256": PINNED_ARCHIVED_ARC_NORMALIZED_SHA256,
        "hellaswag_parquet_sha256": PINNED_ARCHIVED_HS_PARQUET_SHA256,
        "arc_easy_parquet_sha256": PINNED_ARCHIVED_ARC_PARQUET_SHA256,
    }


def verify_datasets_against_archive() -> dict[str, Any]:
    archived = archived_acquisition_hashes()
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_rows = load_normalized_jsonl(hs_meta["normalized_jsonl"])
    arc_rows = load_normalized_jsonl(arc_meta["normalized_jsonl"])
    hs_sha = sha256_jsonl_rows(hs_rows)
    arc_sha = sha256_jsonl_rows(arc_rows)
    hs_ok = (
        hs_sha == archived["hellaswag_normalized_sha256"]
        and hs_meta["normalized_sha256"] == archived["hellaswag_normalized_sha256"]
        and hs_meta["parquet_sha256"] == archived["hellaswag_parquet_sha256"]
    )
    arc_ok = (
        arc_sha == archived["arc_easy_normalized_sha256"]
        and arc_meta["normalized_sha256"] == archived["arc_easy_normalized_sha256"]
        and arc_meta["parquet_sha256"] == archived["arc_easy_parquet_sha256"]
    )
    return {
        "ok": hs_ok and arc_ok,
        "archived": archived,
        "hellaswag": {
            "live_normalized_sha256": hs_sha,
            "acquisition_normalized_sha256": hs_meta["normalized_sha256"],
            "parquet_sha256": hs_meta["parquet_sha256"],
            "match": hs_ok,
            "n_rows": len(hs_rows),
        },
        "arc_easy": {
            "live_normalized_sha256": arc_sha,
            "acquisition_normalized_sha256": arc_meta["normalized_sha256"],
            "parquet_sha256": arc_meta["parquet_sha256"],
            "match": arc_ok,
            "n_rows": len(arc_rows),
        },
        "source_of_truth": str(ARCHIVED_DATASETS),
    }
