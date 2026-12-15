"""Pinned public benchmark datasets, acquisition, and selection (T005-S2-D-R1).

Acquire Hub shards locally, verify revisions, record content hashes, and
normalize schemas while preserving original item IDs. Prepare-only may download
public Hub data (no Modal spend). Paid scoring remains blocked until activation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

# Public Hub datasets (verified against live Hub SHA, 2026-12-14).
HELLASWAG_HF_ID = "Rowan/hellaswag"
HELLASWAG_HF_REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
HELLASWAG_SPLIT = "validation"
HELLASWAG_N_FULL = 10042
HELLASWAG_PARQUET = "data/validation-00000-of-00001.parquet"

ARC_EASY_HF_ID = "allenai/ai2_arc"
ARC_EASY_HF_CONFIG = "ARC-Easy"
ARC_EASY_HF_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_EASY_SPLIT = "test"
ARC_EASY_N_FULL = 2376
ARC_EASY_PARQUET = "ARC-Easy/test-00000-of-00001.parquet"

PILOT_N = 100
PILOT_SAMPLE_SEED = 20251214
SELECTION_ALGORITHM = "sha256_rank_v1"

DEFAULT_CACHE_ENV = "ROUTERINTERP_DATASET_CACHE"


def dataset_cache_root() -> Path:
    env = os.environ.get(DEFAULT_CACHE_ENV)
    if env:
        root = Path(env).expanduser().resolve()
    else:
        root = Path.home() / ".cache" / "routerinterp" / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _rank_key(seed: int, index: int) -> str:
    payload = f"{SELECTION_ALGORITHM}:{seed}:{index}".encode()
    return hashlib.sha256(payload).hexdigest()


def deterministic_sample_indices(
    n_total: int,
    n_select: int,
    *,
    seed: int = PILOT_SAMPLE_SEED,
) -> list[int]:
    """Select ``n_select`` indices from ``[0, n_total)`` by stable SHA-256 rank."""
    if n_total < 1:
        raise ValueError("n_total must be positive")
    if n_select < 1:
        raise ValueError("n_select must be positive")
    if n_select > n_total:
        raise ValueError(f"n_select {n_select} > n_total {n_total}")
    ranked = sorted(range(n_total), key=lambda i: _rank_key(seed, i))
    return sorted(ranked[:n_select])


def selection_plan_hash(
    *,
    dataset_id: str,
    revision: str,
    split: str,
    n_total: int,
    n_select: int,
    seed: int,
    indices: list[int],
) -> str:
    body = {
        "algorithm": SELECTION_ALGORITHM,
        "dataset_id": dataset_id,
        "revision": revision,
        "split": split,
        "n_total": n_total,
        "n_select": n_select,
        "seed": seed,
        "indices": indices,
    }
    blob = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_jsonl_rows(rows: list[dict[str, Any]]) -> str:
    blob = (
        "\n".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows
        )
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def normalize_hellaswag_row(raw: dict[str, Any], *, row_index: int) -> dict[str, Any]:
    """Normalize Hub / JSONL row; preserve original ``ind`` as ``item_id``."""
    endings = raw.get("endings")
    if not isinstance(endings, list) or len(endings) != 4:
        raise ValueError(f"hellaswag row {row_index}: endings must be length 4")
    item_id = raw.get("ind", raw.get("item_id", row_index))
    return {
        "item_id": item_id if isinstance(item_id, (str, int)) else str(item_id),
        "activity_label": str(raw["activity_label"]),
        "ctx_a": str(raw["ctx_a"]),
        "ctx_b": str(raw["ctx_b"]),
        "endings": [str(e) for e in endings],
        "label": int(raw["label"]),
        "index": int(row_index),
    }


def normalize_arc_easy_row(raw: dict[str, Any], *, row_index: int) -> dict[str, Any]:
    """Normalize Hub / JSONL row; preserve original ``id`` as ``item_id``."""
    choices_raw = raw.get("choices")
    if (
        isinstance(choices_raw, dict)
        and "text" in choices_raw
        and "label" in choices_raw
    ):
        texts = list(choices_raw["text"])
        labels = list(choices_raw["label"])
        choices = {str(lab): str(txt) for lab, txt in zip(labels, texts, strict=True)}
    elif isinstance(choices_raw, dict):
        choices = {str(k): str(v) for k, v in choices_raw.items()}
    elif isinstance(choices_raw, list):
        keys = ["A", "B", "C", "D"]
        choices = {keys[i]: str(choices_raw[i]) for i in range(len(choices_raw))}
    else:
        raise TypeError(f"arc row {row_index}: unsupported choices")
    answer = raw.get("answerKey", raw.get("label"))
    item_id = raw.get("id", raw.get("item_id", row_index))
    return {
        "item_id": item_id if isinstance(item_id, (str, int)) else str(item_id),
        "question": str(raw["question"]),
        "choices": choices,
        "label": answer,
        "index": int(row_index),
    }


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "pyarrow is required to read Hub parquet shards; "
            "pip install 'pyarrow' or install huginn-planning extras"
        ) from exc
    table = pq.read_table(path)
    cols = table.to_pydict()
    n = table.num_rows
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append({k: cols[k][i] for k in cols})
    return rows


def _download_hub_file(
    *,
    repo_id: str,
    filename: str,
    revision: str,
    dest_dir: Path,
) -> Path:
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        revision=revision,
        local_dir=str(dest_dir),
    )
    return Path(path)


def acquire_hellaswag(
    *,
    cache_root: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download pinned HellaSwag validation shard; write normalized JSONL + hashes."""
    root = (cache_root or dataset_cache_root()) / "hellaswag" / HELLASWAG_HF_REVISION
    root.mkdir(parents=True, exist_ok=True)
    jsonl_path = root / "validation_normalized.jsonl"
    meta_path = root / "acquisition.json"
    if jsonl_path.is_file() and meta_path.is_file() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # Rebind paths to this host cache (meta may be staged cross-machine).
        meta = dict(meta)
        meta["normalized_jsonl"] = str(jsonl_path)
        return meta

    parquet = _download_hub_file(
        repo_id=HELLASWAG_HF_ID,
        filename=HELLASWAG_PARQUET,
        revision=HELLASWAG_HF_REVISION,
        dest_dir=root / "hub",
    )
    parquet_sha = sha256_file(parquet)
    raw_rows = _read_parquet_rows(parquet)
    if len(raw_rows) != HELLASWAG_N_FULL:
        raise RuntimeError(
            f"HellaSwag validation rows {len(raw_rows)} != {HELLASWAG_N_FULL}"
        )
    normalized = [
        normalize_hellaswag_row(row, row_index=i) for i, row in enumerate(raw_rows)
    ]
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in normalized:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    content_sha = sha256_jsonl_rows(normalized)
    meta = {
        "benchmark": "HellaSwag",
        "hf_id": HELLASWAG_HF_ID,
        "hf_revision": HELLASWAG_HF_REVISION,
        "split": HELLASWAG_SPLIT,
        "parquet_path": str(parquet),
        "parquet_sha256": parquet_sha,
        "normalized_jsonl": str(jsonl_path),
        "normalized_sha256": content_sha,
        "n_rows": len(normalized),
        "item_id_field": "ind→item_id",
        "revision_verified": True,
        "downloaded": True,
    }
    meta_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


def acquire_arc_easy(
    *,
    cache_root: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download pinned ARC-Easy test shard; write normalized JSONL + hashes."""
    root = (cache_root or dataset_cache_root()) / "arc_easy" / ARC_EASY_HF_REVISION
    root.mkdir(parents=True, exist_ok=True)
    jsonl_path = root / "test_normalized.jsonl"
    meta_path = root / "acquisition.json"
    if jsonl_path.is_file() and meta_path.is_file() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = dict(meta)
        meta["normalized_jsonl"] = str(jsonl_path)
        return meta

    parquet = _download_hub_file(
        repo_id=ARC_EASY_HF_ID,
        filename=ARC_EASY_PARQUET,
        revision=ARC_EASY_HF_REVISION,
        dest_dir=root / "hub",
    )
    parquet_sha = sha256_file(parquet)
    raw_rows = _read_parquet_rows(parquet)
    if len(raw_rows) != ARC_EASY_N_FULL:
        raise RuntimeError(f"ARC-Easy test rows {len(raw_rows)} != {ARC_EASY_N_FULL}")
    normalized = [
        normalize_arc_easy_row(row, row_index=i) for i, row in enumerate(raw_rows)
    ]
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in normalized:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    content_sha = sha256_jsonl_rows(normalized)
    meta = {
        "benchmark": "ARC-Easy",
        "hf_id": ARC_EASY_HF_ID,
        "hf_config": ARC_EASY_HF_CONFIG,
        "hf_revision": ARC_EASY_HF_REVISION,
        "split": ARC_EASY_SPLIT,
        "parquet_path": str(parquet),
        "parquet_sha256": parquet_sha,
        "normalized_jsonl": str(jsonl_path),
        "normalized_sha256": content_sha,
        "n_rows": len(normalized),
        "item_id_field": "id→item_id",
        "revision_verified": True,
        "downloaded": True,
    }
    meta_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


def load_normalized_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_normalized_rows(
    rows: list[dict[str, Any]],
    indices: list[int],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for idx in indices:
        if idx < 0 or idx >= len(rows):
            raise IndexError(f"selection index {idx} out of range {len(rows)}")
        row = dict(rows[idx])
        row["selection_index"] = int(idx)
        selected.append(row)
    return selected


def hellaswag_pilot_selection() -> dict[str, Any]:
    indices = deterministic_sample_indices(
        HELLASWAG_N_FULL, PILOT_N, seed=PILOT_SAMPLE_SEED
    )
    return {
        "benchmark": "HellaSwag",
        "hf_id": HELLASWAG_HF_ID,
        "hf_revision": HELLASWAG_HF_REVISION,
        "split": HELLASWAG_SPLIT,
        "n_full": HELLASWAG_N_FULL,
        "n_select": PILOT_N,
        "seed": PILOT_SAMPLE_SEED,
        "algorithm": SELECTION_ALGORITHM,
        "indices": indices,
        "selection_plan_sha256": selection_plan_hash(
            dataset_id=HELLASWAG_HF_ID,
            revision=HELLASWAG_HF_REVISION,
            split=HELLASWAG_SPLIT,
            n_total=HELLASWAG_N_FULL,
            n_select=PILOT_N,
            seed=PILOT_SAMPLE_SEED,
            indices=indices,
        ),
        "item_id_field": "item_id",
        "preserves_original_item_ids": True,
        "dataset_bytes_hash_status": "deferred_until_download",
    }


def arc_easy_pilot_selection() -> dict[str, Any]:
    indices = deterministic_sample_indices(
        ARC_EASY_N_FULL, PILOT_N, seed=PILOT_SAMPLE_SEED
    )
    return {
        "benchmark": "ARC-Easy",
        "hf_id": ARC_EASY_HF_ID,
        "hf_config": ARC_EASY_HF_CONFIG,
        "hf_revision": ARC_EASY_HF_REVISION,
        "split": ARC_EASY_SPLIT,
        "n_full": ARC_EASY_N_FULL,
        "n_select": PILOT_N,
        "seed": PILOT_SAMPLE_SEED,
        "algorithm": SELECTION_ALGORITHM,
        "indices": indices,
        "selection_plan_sha256": selection_plan_hash(
            dataset_id=f"{ARC_EASY_HF_ID}:{ARC_EASY_HF_CONFIG}",
            revision=ARC_EASY_HF_REVISION,
            split=ARC_EASY_SPLIT,
            n_total=ARC_EASY_N_FULL,
            n_select=PILOT_N,
            seed=PILOT_SAMPLE_SEED,
            indices=indices,
        ),
        "item_id_field": "item_id",
        "preserves_original_item_ids": True,
        "dataset_bytes_hash_status": "deferred_until_download",
    }


def acquire_pilot_datasets(
    *,
    cache_root: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Acquire both pilot datasets and attach selection + content hashes."""
    hs_acq = acquire_hellaswag(cache_root=cache_root, force=force)
    arc_acq = acquire_arc_easy(cache_root=cache_root, force=force)
    hs_sel = hellaswag_pilot_selection()
    arc_sel = arc_easy_pilot_selection()
    hs_out = {
        **hs_sel,
        "acquisition": hs_acq,
        "dataset_bytes_hash_status": "recorded",
        "parquet_sha256": hs_acq["parquet_sha256"],
        "normalized_sha256": hs_acq["normalized_sha256"],
    }
    arc_out = {
        **arc_sel,
        "acquisition": arc_acq,
        "dataset_bytes_hash_status": "recorded",
        "parquet_sha256": arc_acq["parquet_sha256"],
        "normalized_sha256": arc_acq["normalized_sha256"],
    }
    return {
        "task_id": "T005-S2-D-R1-DATA",
        "downloaded": True,
        "pilot_n": PILOT_N,
        "diagnostic_only": True,
        "not_full_benchmark_equivalence": True,
        "hellaswag": hs_out,
        "arc_easy": arc_out,
        "prohibitions": [
            "do_not_alter_selection_seed_or_algorithm",
            "do_not_treat_N100_as_full_benchmark_equivalence",
            "do_not_drop_original_item_ids",
        ],
    }


def pinned_benchmark_datasets() -> dict[str, Any]:
    """Pin document without requiring download (selection + revisions only)."""
    hs = hellaswag_pilot_selection()
    arc = arc_easy_pilot_selection()
    return {
        "task_id": "T005-S2-D-DATA",
        "downloaded": False,
        "pilot_n": PILOT_N,
        "diagnostic_only": True,
        "not_full_benchmark_equivalence": True,
        "hellaswag": hs,
        "arc_easy": arc,
        "prohibitions": [
            "do_not_alter_selection_seed_or_algorithm",
            "do_not_treat_N100_as_full_benchmark_equivalence",
            "do_not_drop_original_item_ids",
        ],
    }


def write_synthetic_pilot_fixtures(dest: Path) -> dict[str, Path]:
    """Write tiny synthetic normalized JSONL fixtures for local mocked tests."""
    dest.mkdir(parents=True, exist_ok=True)
    hs_rows = [
        normalize_hellaswag_row(
            {
                "ind": 1000 + i,
                "activity_label": "Cooking",
                "ctx_a": f"Person {i} enters a kitchen.",
                "ctx_b": "they",
                "endings": [
                    "boil water.",
                    "fly away.",
                    "turn to stone.",
                    "vanish.",
                ],
                "label": 0,
            },
            row_index=i,
        )
        for i in range(8)
    ]
    arc_rows = [
        normalize_arc_easy_row(
            {
                "id": f"synth_{i}",
                "question": f"Which is liquid {i}?",
                "choices": {
                    "text": ["ice", "water", "steam", "rock"],
                    "label": ["A", "B", "C", "D"],
                },
                "answerKey": "B",
            },
            row_index=i,
        )
        for i in range(8)
    ]
    hs_path = dest / "hellaswag_synth.jsonl"
    arc_path = dest / "arc_easy_synth.jsonl"
    hs_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in hs_rows) + "\n",
        encoding="utf-8",
    )
    arc_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in arc_rows) + "\n",
        encoding="utf-8",
    )
    return {"hellaswag": hs_path, "arc_easy": arc_path}
