"""Stage and attach locally acquired pilot benchmark selections (T005-S2-E).

Avoids remote parquet downloads and extra image dependencies by attaching
pre-normalized N=100 JSON selections whose parent corpus hashes match
T005-S2-D-R1 acquisition records.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import (
    PILOT_N,
    load_normalized_jsonl,
    select_normalized_rows,
    sha256_file,
)
from routerinterp.fidelity.frozen_expert import parse_arc_easy_row
from routerinterp.fidelity.hellaswag import parse_hellaswag_row

PILOT_DATA_REMOTE_DIR = "/pilot_data"
HELLASWAG_SELECTION_NAME = "hellaswag_n100.json"
ARC_EASY_SELECTION_NAME = "arc_easy_n100.json"
MANIFEST_NAME = "manifest.json"
R1_DATASETS_RECORD = Path("execution_records/t005s2d_r1/datasets.json")


def r1_datasets_record_path() -> Path:
    return repo_root() / R1_DATASETS_RECORD


def load_r1_acquisition_record() -> dict[str, Any]:
    path = r1_datasets_record_path()
    if not path.is_file():
        raise FileNotFoundError(f"missing R1 datasets record: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def default_staging_dir() -> Path:
    return repo_root() / "execution_records" / "t005s2e" / "pilot_data"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: Any) -> str:
    blob = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(blob, encoding="utf-8")
    return _sha256_bytes(blob.encode("utf-8"))


def verify_normalized_against_r1(
    *,
    hellaswag_jsonl: Path,
    arc_easy_jsonl: Path,
    r1: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify exact content hashes of acquired normalized corpora vs R1."""
    record = r1 or load_r1_acquisition_record()
    hs_exp = record["hellaswag"]["acquisition"]["normalized_sha256"]
    arc_exp = record["arc_easy"]["acquisition"]["normalized_sha256"]
    # Prefer recorded normalized_sha256 of row-canonical form; also accept
    # file-bytes hash equality against the acquisition path when present.
    hs_rows = load_normalized_jsonl(hellaswag_jsonl)
    arc_rows = load_normalized_jsonl(arc_easy_jsonl)
    from routerinterp.fidelity.datasets import sha256_jsonl_rows

    hs_got = sha256_jsonl_rows(hs_rows)
    arc_got = sha256_jsonl_rows(arc_rows)
    hs_file = sha256_file(hellaswag_jsonl)
    arc_file = sha256_file(arc_easy_jsonl)
    return {
        "ok": hs_got == hs_exp and arc_got == arc_exp,
        "hellaswag": {
            "expected_normalized_sha256": hs_exp,
            "actual_normalized_sha256": hs_got,
            "file_sha256": hs_file,
            "n_rows": len(hs_rows),
            "match": hs_got == hs_exp,
        },
        "arc_easy": {
            "expected_normalized_sha256": arc_exp,
            "actual_normalized_sha256": arc_got,
            "file_sha256": arc_file,
            "n_rows": len(arc_rows),
            "match": arc_got == arc_exp,
        },
        "r1_record": str(r1_datasets_record_path()),
    }


def stage_pilot_selection_files(
    *,
    dest: Path | None = None,
    hellaswag_jsonl: Path | None = None,
    arc_easy_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Materialize N=100 selections from verified local normalized corpora."""
    r1 = load_r1_acquisition_record()
    hs_path = hellaswag_jsonl or Path(
        r1["hellaswag"]["acquisition"]["normalized_jsonl"]
    )
    arc_path = arc_easy_jsonl or Path(r1["arc_easy"]["acquisition"]["normalized_jsonl"])
    if not hs_path.is_file() or not arc_path.is_file():
        raise FileNotFoundError(
            "normalized corpora missing; re-run acquire_pilot_datasets locally"
        )
    hash_check = verify_normalized_against_r1(
        hellaswag_jsonl=hs_path, arc_easy_jsonl=arc_path, r1=r1
    )
    if not hash_check["ok"]:
        raise RuntimeError(f"normalized corpus hash mismatch vs R1: {hash_check}")

    hs_rows = load_normalized_jsonl(hs_path)
    arc_rows = load_normalized_jsonl(arc_path)
    hs_sel = select_normalized_rows(hs_rows, list(r1["hellaswag"]["indices"]))
    arc_sel = select_normalized_rows(arc_rows, list(r1["arc_easy"]["indices"]))
    if len(hs_sel) != PILOT_N or len(arc_sel) != PILOT_N:
        raise RuntimeError("selection size != 100")

    # Parse with actual evaluators; do not drop items.
    hs_ex = [parse_hellaswag_row(r, index=int(r["index"])) for r in hs_sel]
    arc_ex = [parse_arc_easy_row(r, index=int(r["index"])) for r in arc_sel]
    hs_ids = [ex.item_id for ex in hs_ex]
    arc_ids = [ex.item_id for ex in arc_ex]
    if len(set(hs_ids)) != PILOT_N:
        raise RuntimeError("HellaSwag item IDs not unique / not 100")
    if len(set(arc_ids)) != PILOT_N:
        raise RuntimeError("ARC-Easy item IDs not unique / not 100")

    out = dest or default_staging_dir()
    out.mkdir(parents=True, exist_ok=True)
    hs_file = out / HELLASWAG_SELECTION_NAME
    arc_file = out / ARC_EASY_SELECTION_NAME
    hs_sha = _write_json(hs_file, hs_sel)
    arc_sha = _write_json(arc_file, arc_sel)
    manifest = {
        "task_id": "T005-S2-E-PILOT-DATA",
        "pilot_n": PILOT_N,
        "remote_dir": PILOT_DATA_REMOTE_DIR,
        "hellaswag": {
            "filename": HELLASWAG_SELECTION_NAME,
            "selection_sha256": hs_sha,
            "n": len(hs_sel),
            "unique_item_ids": len(set(hs_ids)),
            "item_ids": hs_ids,
            "parent_normalized_sha256": hash_check["hellaswag"][
                "actual_normalized_sha256"
            ],
            "r1_match": True,
            "hf_revision": r1["hellaswag"]["hf_revision"],
            "indices": list(r1["hellaswag"]["indices"]),
        },
        "arc_easy": {
            "filename": ARC_EASY_SELECTION_NAME,
            "selection_sha256": arc_sha,
            "n": len(arc_sel),
            "unique_item_ids": len(set(arc_ids)),
            "item_ids": arc_ids,
            "parent_normalized_sha256": hash_check["arc_easy"][
                "actual_normalized_sha256"
            ],
            "r1_match": True,
            "hf_revision": r1["arc_easy"]["hf_revision"],
            "indices": list(r1["arc_easy"]["indices"]),
            "n_choice_histogram": _choice_hist(arc_ex),
        },
        "hash_verification": hash_check,
        "no_remote_parquet_download": True,
        "no_extra_image_deps": True,
    }
    man_sha = _write_json(out / MANIFEST_NAME, manifest)
    return {
        "staging_dir": str(out),
        "manifest_sha256": man_sha,
        "hellaswag_path": str(hs_file),
        "arc_easy_path": str(arc_file),
        "manifest": manifest,
        "ok": True,
    }


def _choice_hist(examples: list[Any]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for ex in examples:
        key = str(len(ex.choices))
        hist[key] = hist.get(key, 0) + 1
    return hist


def attach_pilot_data_to_image(image: Any, staging_dir: Path | str) -> Any:
    """Attach staged selection JSON to the existing Modal image (copy=True)."""
    root = Path(staging_dir)
    for name in (HELLASWAG_SELECTION_NAME, ARC_EASY_SELECTION_NAME, MANIFEST_NAME):
        local = root / name
        if not local.is_file():
            raise FileNotFoundError(f"missing staged pilot file: {local}")
        image = image.add_local_file(
            str(local),
            remote_path=f"{PILOT_DATA_REMOTE_DIR}/{name}",
            copy=True,
        )
    return image


def load_attached_pilot_examples(
    remote_dir: Path | str = PILOT_DATA_REMOTE_DIR,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Load N=100 examples from attached pilot_data (no Hub / parquet)."""
    root = Path(remote_dir)
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    hs_rows = json.loads((root / HELLASWAG_SELECTION_NAME).read_text(encoding="utf-8"))
    arc_rows = json.loads((root / ARC_EASY_SELECTION_NAME).read_text(encoding="utf-8"))
    if len(hs_rows) != PILOT_N or len(arc_rows) != PILOT_N:
        raise RuntimeError(
            f"attached selection size mismatch: hs={len(hs_rows)} arc={len(arc_rows)}"
        )
    hs_blob = json.dumps(hs_rows, indent=2, sort_keys=True) + "\n"
    arc_blob = json.dumps(arc_rows, indent=2, sort_keys=True) + "\n"
    if _sha256_bytes(hs_blob.encode()) != manifest["hellaswag"]["selection_sha256"]:
        raise RuntimeError("attached HellaSwag selection hash mismatch")
    if _sha256_bytes(arc_blob.encode()) != manifest["arc_easy"]["selection_sha256"]:
        raise RuntimeError("attached ARC-Easy selection hash mismatch")
    hs_ex = [parse_hellaswag_row(r, index=int(r["index"])) for r in hs_rows]
    arc_ex = [parse_arc_easy_row(r, index=int(r["index"])) for r in arc_rows]
    hs_ids = [ex.item_id for ex in hs_ex]
    arc_ids = [ex.item_id for ex in arc_ex]
    if len(set(hs_ids)) != PILOT_N or len(set(arc_ids)) != PILOT_N:
        raise RuntimeError("attached selections must have 100 unique item IDs each")
    meta = {
        "source": "attached_pilot_data",
        "remote_dir": str(root),
        "no_remote_parquet_download": True,
        "manifest": manifest,
        "hellaswag_n": len(hs_ex),
        "arc_easy_n": len(arc_ex),
        "hellaswag_item_ids": hs_ids,
        "arc_easy_item_ids": arc_ids,
    }
    return hs_ex, arc_ex, meta


def parse_all_selected_locally() -> dict[str, Any]:
    """Preflight: parse all 100 selected items with actual evaluators."""
    staged = stage_pilot_selection_files()
    root = Path(staged["staging_dir"])
    hs_ex, arc_ex, meta = load_attached_pilot_examples(root)
    return {
        "ok": (
            len(hs_ex) == PILOT_N
            and len(arc_ex) == PILOT_N
            and len(set(meta["hellaswag_item_ids"])) == PILOT_N
            and len(set(meta["arc_easy_item_ids"])) == PILOT_N
        ),
        "hellaswag_n": len(hs_ex),
        "arc_easy_n": len(arc_ex),
        "hellaswag_unique_ids": len(set(meta["hellaswag_item_ids"])),
        "arc_easy_unique_ids": len(set(meta["arc_easy_item_ids"])),
        "arc_choice_histogram": staged["manifest"]["arc_easy"]["n_choice_histogram"],
        "staging": {
            "dir": staged["staging_dir"],
            "manifest_sha256": staged["manifest_sha256"],
        },
        "hash_verification": staged["manifest"]["hash_verification"],
    }
