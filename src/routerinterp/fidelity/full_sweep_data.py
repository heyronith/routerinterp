"""Stage and attach full normalized benchmark corpora (T005-S2-H-R1).

Attaches locally acquired normalized JSONL (no remote parquet on Modal).
Checkpoints are written under the models volume for durable resume.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import (
    ARC_EASY_N_FULL,
    HELLASWAG_N_FULL,
    acquire_arc_easy,
    acquire_hellaswag,
    load_normalized_jsonl,
    sha256_file,
    sha256_jsonl_rows,
)

FULL_SWEEP_DATA_REMOTE_DIR = "/full_sweep_data"
CHECKPOINT_VOLUME_SUBDIR = "eval_checkpoints/t005s2h"
HELLASWAG_JSONL_NAME = "hellaswag_validation_normalized.jsonl"
ARC_EASY_JSONL_NAME = "arc_easy_test_normalized.jsonl"
MANIFEST_NAME = "manifest.json"


def default_staging_dir() -> Path:
    return repo_root() / "execution_records" / "t005s2h_r1" / "full_sweep_data"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stage_full_sweep_datasets(
    *,
    dest: Path | None = None,
) -> dict[str, Any]:
    """Copy acquired normalized JSONL into a staging directory for image attach."""
    out = dest or default_staging_dir()
    out.mkdir(parents=True, exist_ok=True)
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_src = Path(hs_meta["normalized_jsonl"])
    arc_src = Path(arc_meta["normalized_jsonl"])
    hs_dest = out / HELLASWAG_JSONL_NAME
    arc_dest = out / ARC_EASY_JSONL_NAME
    shutil.copy2(hs_src, hs_dest)
    shutil.copy2(arc_src, arc_dest)
    hs_rows = load_normalized_jsonl(hs_dest)
    arc_rows = load_normalized_jsonl(arc_dest)
    hs_sha = sha256_jsonl_rows(hs_rows)
    arc_sha = sha256_jsonl_rows(arc_rows)
    if len(hs_rows) != HELLASWAG_N_FULL:
        raise RuntimeError(f"staged HellaSwag n={len(hs_rows)} != {HELLASWAG_N_FULL}")
    if len(arc_rows) != ARC_EASY_N_FULL:
        raise RuntimeError(f"staged ARC n={len(arc_rows)} != {ARC_EASY_N_FULL}")
    if hs_sha != hs_meta["normalized_sha256"]:
        raise RuntimeError("HellaSwag staged hash mismatch vs acquisition")
    if arc_sha != arc_meta["normalized_sha256"]:
        raise RuntimeError("ARC-Easy staged hash mismatch vs acquisition")
    manifest = {
        "hellaswag": {
            "filename": HELLASWAG_JSONL_NAME,
            "n_rows": len(hs_rows),
            "normalized_sha256": hs_sha,
            "file_sha256": sha256_file(hs_dest),
            "hf_revision": hs_meta["hf_revision"],
            "resume_key": "index",
        },
        "arc_easy": {
            "filename": ARC_EASY_JSONL_NAME,
            "n_rows": len(arc_rows),
            "normalized_sha256": arc_sha,
            "file_sha256": sha256_file(arc_dest),
            "hf_revision": arc_meta["hf_revision"],
            "resume_key": "item_id",
        },
        "no_remote_parquet_download": True,
        "checkpoint_volume_subdir": CHECKPOINT_VOLUME_SUBDIR,
    }
    man_path = out / MANIFEST_NAME
    blob = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    man_path.write_text(blob, encoding="utf-8")
    return {
        "staging_dir": str(out),
        "manifest_path": str(man_path),
        "manifest_sha256": _sha256_bytes(blob.encode("utf-8")),
        "manifest": manifest,
        "hellaswag_path": str(hs_dest),
        "arc_easy_path": str(arc_dest),
        "ok": True,
    }


def attach_full_sweep_data_to_image(image: Any, staging_dir: Path | str) -> Any:
    """Attach staged full corpora under ``FULL_SWEEP_DATA_REMOTE_DIR``."""
    root = Path(staging_dir)
    for name in (HELLASWAG_JSONL_NAME, ARC_EASY_JSONL_NAME, MANIFEST_NAME):
        local = root / name
        if not local.is_file():
            raise FileNotFoundError(f"missing staged full-sweep file: {local}")
        image = image.add_local_file(
            str(local),
            remote_path=f"{FULL_SWEEP_DATA_REMOTE_DIR}/{name}",
            copy=True,
        )
    return image


def load_attached_full_sweep_paths(
    remote_dir: str = FULL_SWEEP_DATA_REMOTE_DIR,
) -> dict[str, Any]:
    root = Path(remote_dir)
    man = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    hs_path = root / man["hellaswag"]["filename"]
    arc_path = root / man["arc_easy"]["filename"]
    if not hs_path.is_file() or not arc_path.is_file():
        raise FileNotFoundError(f"missing attached full-sweep data under {root}")
    return {
        "manifest": man,
        "hellaswag_jsonl": hs_path,
        "arc_easy_jsonl": arc_path,
        "no_remote_parquet_download": True,
    }


def volume_checkpoint_root(
    volume_mount: str | Path,
    *,
    benchmark: str,
) -> Path:
    root = Path(volume_mount) / CHECKPOINT_VOLUME_SUBDIR / benchmark
    root.mkdir(parents=True, exist_ok=True)
    return root
