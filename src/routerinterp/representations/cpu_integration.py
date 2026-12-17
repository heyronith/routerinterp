"""T010-R7 CPU integration body for the GPU image filesystem layout."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.datasets.config import load_dataset_config, load_qc_config
from routerinterp.datasets.normalize import word_count
from routerinterp.datasets.qc import QCEngine
from routerinterp.execution.budget import load_compute_config
from routerinterp.execution.budget_types import repo_root
from routerinterp.models.pins import load_huginn_pins
from routerinterp.representations.artifacts import read_json, sha256_file
from routerinterp.representations.catalog import narrative_text
from routerinterp.representations.completeness import verify_extraction_output
from routerinterp.representations.covariates import (
    narrative_covariates,
    resolve_extraction_lexicon,
)
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.extract import (
    extract_discovery_partitions,
    extract_one,
)
from routerinterp.representations.identity import TOKENIZER_JSON_SHA256, sha256_text
from routerinterp.representations.job import (
    _sorted_smoke_rows,
    load_pinned_checkpoint_tokenizer,
)
from routerinterp.representations.remote_fs import (
    REMOTE_ROOT,
    assert_remote_image_layout,
    extraction_runtime_filesystem_dependencies,
    inspect_runtime_filesystem,
)
from routerinterp.representations.runtime import assert_special_token_policy
from routerinterp.representations.spec import (
    DENOISING_POOL,
    LEXICON_REMOTE_PATH,
    PRIMARY_POOL,
    R7_CPU_RUN_ID,
)
from routerinterp.representations.tokenize import (
    FixtureCharTokenizer,
    tokenize_narrative,
)
from routerinterp.representations.verify import fixture_rows
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.load import config_from_artifact


def volume_cpu_output_subdir(attempt_id: str) -> str:
    if not attempt_id or "/" in attempt_id or ".." in attempt_id:
        raise ExtractionError(f"invalid execution-attempt ID: {attempt_id!r}")
    return f"t010/attempts/{attempt_id}/cpu_integration"


def _max_positions_from_artifact(artifact_dir: Path) -> int:
    config_path = Path(artifact_dir) / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"required artifact config missing: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return int(config_from_artifact(payload).max_positions)


def _load_configs() -> dict[str, Any]:
    root = repo_root()
    dataset = load_dataset_config()
    qc = load_qc_config()
    pins = load_huginn_pins()
    compute = load_compute_config()
    return {
        "root": str(root),
        "dataset_loaded": bool(dataset),
        "qc_loaded": bool(qc.get("qc")),
        "hub_revision": pins.hub_revision,
        "checkpoint_id": pins.checkpoint_id,
        "manifest_sha256": pins.manifest_sha256,
        "compute_loaded": bool(compute.get("pricing")),
        "default_config_substituted": False,
    }


def _tokenize_smoke_rows(
    tokenizer: Any,
    smoke: dict[str, Any],
    *,
    max_positions: int,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for pool in (PRIMARY_POOL, DENOISING_POOL):
        for row in smoke[pool]:
            text = narrative_text(row)
            tokenized = tokenize_narrative(
                text,
                tokenizer,
                max_positions=max_positions,
                tokenizer_id="pinned_huginn",
                special_token_policy="bos_no_eos",
                add_bos=True,
                add_eos=False,
            )
            specials = assert_special_token_policy(
                tokenized.token_ids,
                tokenizer=tokenizer,
                pretrained=True,
            )
            records.append(
                {
                    "record_id": str(row["record_id"]),
                    "pool": pool,
                    "text_sha256": sha256_text(text),
                    "n_tokens": tokenized.n_tokens,
                    "last_token_index": tokenized.last_token_index,
                    "truncated": False,
                    "special_token_policy": specials,
                }
            )
    if len(records) != 6:
        raise ExtractionError("CPU integration requires the six smoke narratives")
    return {
        "ok": True,
        "n_records": len(records),
        "tokenizer_json_sha256": TOKENIZER_JSON_SHA256,
        "records": records,
        "sealed_test_accessed": False,
    }


def _qc_smoke_rows(smoke: dict[str, Any]) -> dict[str, Any]:
    engine = QCEngine()
    reports: list[dict[str, Any]] = []
    for pool in (PRIMARY_POOL, DENOISING_POOL):
        for row in smoke[pool]:
            text = narrative_text(row)
            category = str(row.get("research_category") or "")
            reports.append(
                {
                    "record_id": str(row["record_id"]),
                    "pool": pool,
                    "n_words": word_count(text),
                    "leak_hits": engine.leak_hits(category, text.casefold())
                    if category
                    else [],
                    "qc_config_loaded": True,
                }
            )
    return {
        "ok": True,
        "n_records": len(reports),
        "min_words": engine.min_words,
        "max_words": engine.max_words,
        "records": reports,
    }


def _vad_smoke_rows(smoke: dict[str, Any]) -> dict[str, Any]:
    lexicon, provenance = resolve_extraction_lexicon(
        allow_cpu_fixture=False,
        lexicon=None,
    )
    if provenance.get("vad_lexicon_status") != "verified" or lexicon is None:
        raise ExtractionError("verified NRC VAD lexicon is required")
    records: list[dict[str, Any]] = []
    for pool in (PRIMARY_POOL, DENOISING_POOL):
        for row in smoke[pool]:
            text = narrative_text(row)
            covariates = narrative_covariates(text, lexicon=lexicon)
            vad = covariates["vad"]
            records.append(
                {
                    "record_id": str(row["record_id"]),
                    "pool": pool,
                    "vad_missing": bool(vad.get("vad_missing")),
                    "n_scored": vad.get("n_scored"),
                    "imputed": False,
                }
            )
    return {
        "ok": True,
        "vad_lexicon_status": provenance["vad_lexicon_status"],
        "vad_lexicon_sha256": provenance["vad_lexicon_sha256"],
        "n_records": len(records),
        "records": records,
    }


def _fixture_capture_persist_reproduce(output_dir: Path) -> dict[str, Any]:
    model = build_tiny_huginn(seed=0, cfg=tiny_fixture_config(loop_times=4))
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    rows = fixture_rows()
    extracted = extract_discovery_partitions(
        model,
        tokenizer,
        output_root=output_dir,
        tokenizer_id="cpu_fixture_char",
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
        lexicon={},
        allow_cpu_fixture=True,
    )
    verification = verify_extraction_output(
        output_dir,
        expected_primary_ids=["p-001", "p-002"],
        expected_denoising_ids=["d-001"],
    )
    original = read_json(output_dir / PRIMARY_POOL / "p-001.json")
    repeated = extract_one(
        model,
        rows[PRIMARY_POOL][1],
        tokenizer,
        pool=PRIMARY_POOL,
        tokenizer_id="cpu_fixture_char",
        lexicon={},
        engine=QCEngine(),
        allow_cpu_fixture=True,
    )
    original_hashes = [
        item.get("last_token_sha256")
        for item in (original.get("capture") or {}).get("iterations") or []
    ]
    repeated_hashes = [
        item.get("last_token_sha256")
        for item in (repeated.get("capture") or {}).get("iterations") or []
    ]
    reproduction_ok = original_hashes == repeated_hashes and bool(original_hashes)
    if not verification.get("ok") or not reproduction_ok:
        raise ExtractionError("fixture capture, persistence, or reproduction failed")
    return {
        "ok": True,
        "n_primary": extracted[PRIMARY_POOL]["n_records"],
        "n_denoising": extracted[DENOISING_POOL]["n_records"],
        "verification": {
            "ok": verification["ok"],
            "n_iterations": verification["n_iterations"],
            "model_dim": verification["model_dim"],
            PRIMARY_POOL: {
                "record_ids": verification[PRIMARY_POOL]["record_ids"],
                "artifact_sha256": verification[PRIMARY_POOL]["artifact_sha256"],
            },
            DENOISING_POOL: {
                "record_ids": verification[DENOISING_POOL]["record_ids"],
                "artifact_sha256": verification[DENOISING_POOL]["artifact_sha256"],
            },
        },
        "reproduction": {
            "ok": reproduction_ok,
            "record_id": "p-001",
            "original_last_token_sha256": original_hashes,
            "repeated_last_token_sha256": repeated_hashes,
        },
        "gpu_jobs_executed": False,
        "pretrained_weights_loaded": False,
    }


def run_cpu_integration_body(
    *,
    git_commit_sha: str,
    attempt_id: str,
    artifact_dir: Path,
    output_dir: Path,
    primary_rows: list[dict[str, Any]],
    denoising_rows: list[dict[str, Any]],
    root: Path | None = None,
    tokenizer_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate the complete non-GPU extraction filesystem and CPU path."""
    if not git_commit_sha or git_commit_sha in {"None", "unknown"}:
        raise RuntimeError("execution Git SHA required")
    if root is not None:
        os.environ["ROUTERINTERP_ROOT"] = str(root)
    layout_root = Path(root) if root is not None else repo_root()
    require_remote = (
        layout_root == REMOTE_ROOT
        or os.environ.get("ROUTERINTERP_REQUIRE_REMOTE_LAYOUT") == "1"
    )
    if require_remote:
        layout = assert_remote_image_layout(layout_root)
    else:
        layout = inspect_runtime_filesystem(root=layout_root)
        if not layout.get("ok"):
            raise FileNotFoundError(
                f"CPU integration filesystem incomplete: {layout}"
            )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(artifact_dir)
    lexicon_path = Path(os.environ.get("ROUTERINTERP_VAD_LEXICON") or "")
    if not lexicon_path.is_file():
        raise FileNotFoundError("verified NRC VAD lexicon path is missing")
    configs = _load_configs()
    tokenizer_root = Path(tokenizer_dir) if tokenizer_dir is not None else artifact_dir
    tokenizer = load_pinned_checkpoint_tokenizer(tokenizer_root)
    max_positions = _max_positions_from_artifact(artifact_dir)
    smoke = _sorted_smoke_rows(primary_rows, denoising_rows)
    tokenization = _tokenize_smoke_rows(
        tokenizer, smoke, max_positions=max_positions
    )
    qc = _qc_smoke_rows(smoke)
    vad = _vad_smoke_rows(smoke)
    fixture = _fixture_capture_persist_reproduce(output_dir)
    body = {
        "ok": bool(
            configs["qc_loaded"]
            and tokenization["ok"]
            and qc["ok"]
            and vad["ok"]
            and fixture["ok"]
        ),
        "run_id": R7_CPU_RUN_ID,
        "attempt_id": attempt_id,
        "git_commit_sha": git_commit_sha,
        "gpu_jobs_executed": False,
        "cuda_required": False,
        "pretrained_weights_loaded": False,
        "sealed_test_accessed": False,
        "default_config_substituted": False,
        "routerinterp_root": str(repo_root()),
        "filesystem": layout,
        "dependencies": extraction_runtime_filesystem_dependencies(),
        "configs": configs,
        "tokenizer_json_sha256": sha256_file(
            tokenizer.tokenizer_dir / "tokenizer.json"
        ),
        "tokenization": tokenization,
        "qc": qc,
        "vad": vad,
        "fixture": fixture,
        "output_dir": str(output_dir),
        "artifact_dir": str(artifact_dir),
        "lexicon_path": str(lexicon_path),
        "lexicon_remote_path": LEXICON_REMOTE_PATH,
        "expected_remote_root": str(REMOTE_ROOT),
    }
    (output_dir / "cpu_integration.json").write_text(
        json.dumps(body, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return body
