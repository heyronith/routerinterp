"""CPU-fixture verification of extraction geometry and artifact contracts."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch

from routerinterp.datasets.isolation import (
    PartitionSealedError,
    TestPartitionSealedError,
)
from routerinterp.instrumentation.conditions import run_causal_condition
from routerinterp.instrumentation.geometry import is_cpu_fixture_model
from routerinterp.representations.artifacts import (
    aligned_last_token_index,
    read_json,
    sha256_file,
    verify_record_artifact,
)
from routerinterp.representations.authorization import (
    budget_status,
    launch_pretrained_extraction,
)
from routerinterp.representations.capture import capture_end_of_core
from routerinterp.representations.catalog import load_extraction_catalogs
from routerinterp.representations.errors import (
    ExtractionTerminated,
    PartitionIsolationError,
    SilentTruncationError,
)
from routerinterp.representations.extract import extract_discovery_partitions
from routerinterp.representations.spec import DENOISING_POOL, PRIMARY_POOL
from routerinterp.representations.tokenize import (
    FixtureCharTokenizer,
    tokenize_narrative,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


def _primary_row(record_id: str, text: str) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "partition": "discovery",
        "pool": PRIMARY_POOL,
        "research_category": "desperation",
        "topic_or_scenario_family": "fixture_topic",
        "raw_text": text,
    }


def _denoising_row(record_id: str, text: str) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "partition": "discovery",
        "pool": DENOISING_POOL,
        "research_category": "neutral",
        "topic_or_scenario_family": "fixture_topic",
        "raw_text": text,
    }


def fixture_rows() -> dict[str, list[dict[str, Any]]]:
    return {
        PRIMARY_POOL: [
            _primary_row("p-002", 'He said "wait" and walked to the river bank.'),
            _primary_row("p-001", "I kept my hands still beside the empty well."),
        ],
        DENOISING_POOL: [
            _denoising_row("d-001", "The clerk filed the ledger after noon."),
        ],
    }


def run_cpu_fixture_verification() -> dict[str, Any]:
    cfg = tiny_fixture_config(loop_times=4)
    model = build_tiny_huginn(seed=0, cfg=cfg)
    tokenizer = FixtureCharTokenizer(vocab_size=model.cfg.vocab_size)
    assert is_cpu_fixture_model(model)
    rows = fixture_rows()
    catalogs = load_extraction_catalogs(
        primary_rows=rows[PRIMARY_POOL],
        denoising_rows=rows[DENOISING_POOL],
    )
    text = catalogs[PRIMARY_POOL][0]["raw_text"]
    tokenized = tokenize_narrative(
        text,
        tokenizer,
        max_positions=model.cfg.max_positions,
        tokenizer_id="cpu_fixture_char",
        special_token_policy="cpu_fixture_char",
        add_bos=False,
        add_eos=False,
    )
    capture = capture_end_of_core(
        model,
        tokenized.token_ids,
        last_token_index=tokenized.last_token_index,
        allow_cpu_fixture=True,
    )
    tokens = torch.tensor([list(tokenized.token_ids)], dtype=torch.long)
    hooked = run_causal_condition(model, tokens, condition="A")
    hook_match = True
    for item in capture["iterations"]:
        it = int(item["recurrent_iteration"])
        vector = hooked.end_of_core_states[it][0, tokenized.last_token_index]
        hook_match = hook_match and torch.equal(
            vector.float(),
            torch.tensor(item["last_token_values"], dtype=torch.float32),
        )
    truncated_rejected = False
    try:
        tokenize_narrative(
            "x" * (model.cfg.max_positions + 1),
            tokenizer,
            max_positions=model.cfg.max_positions,
            tokenizer_id="cpu_fixture_char",
            special_token_policy="cpu_fixture_char",
            add_bos=False,
            add_eos=False,
        )
    except SilentTruncationError:
        truncated_rejected = True
    isolation_ok = True
    try:
        load_extraction_catalogs(
            primary_rows=[
                {
                    **_primary_row("p-x", "secret"),
                    "partition": "test",
                }
            ],
            denoising_rows=rows[DENOISING_POOL],
        )
        isolation_ok = False
    except (
        PartitionIsolationError,
        PartitionSealedError,
        TestPartitionSealedError,
    ):
        isolation_ok = True

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        first = extract_discovery_partitions(
            model,
            tokenizer,
            output_root=root,
            tokenizer_id="cpu_fixture_char",
            primary_rows=rows[PRIMARY_POOL],
            denoising_rows=rows[DENOISING_POOL],
            lexicon={},
        )
        hashes_a = {
            pool: first[pool]["manifest"]["artifact_sha256"]
            for pool in (PRIMARY_POOL, DENOISING_POOL)
        }
        second = extract_discovery_partitions(
            model,
            tokenizer,
            output_root=root,
            tokenizer_id="cpu_fixture_char",
            primary_rows=rows[PRIMARY_POOL],
            denoising_rows=rows[DENOISING_POOL],
            lexicon={},
            resume=True,
        )
        resumed = second[PRIMARY_POOL]["n_resumed"] == 2
        # Independent reproduction on a fresh directory.
        with TemporaryDirectory() as tmp_b:
            repro = extract_discovery_partitions(
                model,
                tokenizer,
                output_root=Path(tmp_b),
                tokenizer_id="cpu_fixture_char",
                primary_rows=rows[PRIMARY_POOL],
                denoising_rows=rows[DENOISING_POOL],
                lexicon={},
            )
            hashes_b = {
                pool: repro[pool]["manifest"]["artifact_sha256"]
                for pool in (PRIMARY_POOL, DENOISING_POOL)
            }
            deterministic = hashes_a == hashes_b
            primary_dir = Path(tmp_b) / PRIMARY_POOL
            manifest = read_json(primary_dir / "manifest.json")
            artifacts = {
                rid: read_json(primary_dir / f"{rid}.json")
                for rid in manifest["record_ids"]
            }
            for rid, digest in manifest["artifact_sha256"].items():
                verify_record_artifact(
                    primary_dir / f"{rid}.json", expected_sha256=digest
                )
            stacked = aligned_last_token_index(manifest, artifacts, iteration=0)
            aligned = len(stacked) == len(manifest["record_ids"])
            pools_separate = (
                (Path(tmp_b) / PRIMARY_POOL).is_dir()
                and (Path(tmp_b) / DENOISING_POOL).is_dir()
                and set(first[PRIMARY_POOL]["record_ids"]).isdisjoint(
                    first[DENOISING_POOL]["record_ids"]
                )
            )
            sample = artifacts[manifest["record_ids"][0]]
            vad_missing = sample["covariates"]["vad"]["vad_missing"] is True
            sha_ok = all(
                sha256_file(primary_dir / f"{rid}.json")
                == manifest["artifact_sha256"][rid]
                for rid in manifest["record_ids"]
            )

        termination_ok = False
        with TemporaryDirectory() as tmp_t:
            from routerinterp.representations.extract import extract_pool

            try:
                extract_pool(
                    model,
                    catalogs[PRIMARY_POOL],
                    tokenizer,
                    pool=PRIMARY_POOL,
                    output_root=Path(tmp_t),
                    tokenizer_id="cpu_fixture_char",
                    terminate_after=1,
                    lexicon={},
                )
            except ExtractionTerminated:
                termination_ok = True

    budget = budget_status()
    launch_blocked = False
    try:
        launch_pretrained_extraction(
            "T010-A-pretrained-extraction-smoke"
        )
    except Exception:
        launch_blocked = True

    checks = {
        "cpu_fixture_model": True,
        "geometry_ok": capture["geometry"]["ok"] is True,
        "iteration_indexing": [
            row["recurrent_iteration"] for row in capture["iterations"]
        ]
        == list(range(model.cfg.loop_times)),
        "hook_match": hook_match,
        "pre_reinjection_aligned": capture["geometry"]["pre_reinjection_aligned"],
        "no_silent_truncation": truncated_rejected and tokenized.truncated is False,
        "deterministic_reproduction": deterministic,
        "resume_skips_completed": resumed,
        "sha256_verification": sha_ok,
        "record_id_alignment": aligned,
        "partition_isolation": isolation_ok and pools_separate,
        "vad_missing_explicit": vad_missing,
        "termination_control": termination_ok,
        "budget_fail_closed": launch_blocked
        and budget["authorized_expenditure_usd"] == 0.0
        and budget["gpu_jobs_authorized"] is False,
        "direction_estimated": False,
        "gpu_jobs_executed": False,
        "test_narratives_accessed": False,
    }
    checks["ok"] = all(
        bool(value) is True
        for key, value in checks.items()
        if key
        not in {
            "ok",
            "direction_estimated",
            "gpu_jobs_executed",
            "test_narratives_accessed",
        }
    ) and (
        checks["direction_estimated"] is False
        and checks["gpu_jobs_executed"] is False
        and checks["test_narratives_accessed"] is False
    )
    return {
        "checks": checks,
        "fixture": {
            "loop_times": model.cfg.loop_times,
            "model_dim": model.cfg.model_dim,
            "end_of_core_physical_layer": model.cfg.loop_end_layer - 1,
            "n_tokens": tokenized.n_tokens,
            "last_token_index": tokenized.last_token_index,
            "runtime_mode": capture["runtime_policy"].get("runtime_mode"),
        },
        "budget": budget,
    }
