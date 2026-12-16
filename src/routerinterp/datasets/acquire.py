"""Acquire pinned emotion-probes narrative files only (T009-A)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

from routerinterp.datasets.config import load_dataset_config
from routerinterp.datasets.paths import evidence_root, raw_root, repo_root

HUB_API = "https://huggingface.co/api/datasets/{hub_id}/revision/{revision}"
TREE_API = (
    "https://huggingface.co/api/datasets/{hub_id}/tree/{revision}/{subdir}"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _get_json(url: str) -> Any:
    req = Request(url, headers={"User-Agent": "routerinterp-t009a"})
    with urlopen(req, timeout=60) as resp:  # noqa: S310 — Hub HTTPS metadata
        return json.loads(resp.read().decode("utf-8"))


def verify_hub_metadata() -> dict[str, Any]:
    cfg = load_dataset_config()
    src = cfg["source"]
    hub_id = src["hub_id"]
    revision = src["revision"]
    meta = _get_json(HUB_API.format(hub_id=hub_id, revision=revision))
    license_ok = meta.get("cardData", {}).get("license") == src["license"]
    sha_ok = meta.get("sha") == revision
    siblings = {row["rfilename"] for row in meta.get("siblings", [])}
    in_scope = {src["files"]["stories"], src["files"]["neutral_stories"]}
    excluded = set(src["excluded_files"].values())
    tree = _get_json(
        TREE_API.format(hub_id=hub_id, revision=revision, subdir="expression")
    )
    lfs = {}
    for row in tree:
        path = row["path"]
        if "lfs" in row:
            lfs[path] = row["lfs"]["oid"]
    hash_ok = all(
        lfs.get(path) == expected
        for path, expected in src["file_hashes"].items()
    )
    return {
        "hub_id": hub_id,
        "revision": revision,
        "license_card": meta.get("cardData", {}).get("license"),
        "license_ok": license_ok,
        "revision_ok": sha_ok,
        "in_scope_present": in_scope <= siblings,
        "excluded_files_exist_on_hub_but_not_downloaded": excluded <= siblings,
        "lfs_hashes": lfs,
        "lfs_hashes_match_spec": hash_ok,
        "doi": src["doi"],
        "author": src["author"],
        "misidentify_as_anthropic_original": False,
        "ok": bool(
            license_ok
            and sha_ok
            and in_scope <= siblings
            and hash_ok
        ),
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
    }


def download_in_scope_files() -> dict[str, Path]:
    from huggingface_hub import hf_hub_download

    cfg = load_dataset_config()
    src = cfg["source"]
    dest = raw_root()
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for key, filename in src["files"].items():
        path = hf_hub_download(
            repo_id=src["hub_id"],
            repo_type="dataset",
            revision=src["revision"],
            filename=filename,
            local_dir=str(dest),
        )
        out[key] = Path(path)
    # Hard fail if excluded files were materialized.
    for excluded in src["excluded_files"].values():
        if (dest / excluded).exists():
            raise RuntimeError(f"excluded file present: {excluded}")
    return out


def verify_local_files() -> dict[str, Any]:
    cfg = load_dataset_config()
    src = cfg["source"]
    dest = raw_root()
    files: dict[str, Any] = {}
    ok = True
    expected_schemas = {
        src["files"]["stories"]: ["emotion", "topic", "story"],
        src["files"]["neutral_stories"]: ["topic", "story"],
    }
    expected_rows = {
        src["files"]["stories"]: 205200,
        src["files"]["neutral_stories"]: 1200,
    }
    for filename, expected_hash in src["file_hashes"].items():
        path = dest / filename
        if not path.is_file():
            files[filename] = {"ok": False, "error": "missing"}
            ok = False
            continue
        digest = sha256_file(path)
        table = pq.read_table(path)
        schema_ok = list(table.column_names) == expected_schemas[filename]
        rows_ok = table.num_rows == expected_rows[filename]
        file_ok = digest == expected_hash and schema_ok and rows_ok
        ok = ok and file_ok
        files[filename] = {
            "path": str(path.relative_to(repo_root())),
            "sha256": digest,
            "expected_sha256": expected_hash,
            "hash_ok": digest == expected_hash,
            "size_bytes": path.stat().st_size,
            "n_rows": table.num_rows,
            "schema": list(table.column_names),
            "schema_ok": schema_ok,
            "rows_ok": rows_ok,
            "ok": file_ok,
        }
    return {"ok": ok, "files": files}


def write_provenance(meta: dict[str, Any], local: dict[str, Any]) -> Path:
    out = evidence_root()
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_id": "T009-A",
        "source": load_dataset_config()["source"],
        "hub_metadata": meta,
        "local_files": local,
        "deflection_dialogues_downloaded": False,
        "expenditure_usd": 0.0,
        "ok": bool(meta.get("ok") and local.get("ok")),
    }
    path = out / "source_provenance.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path
