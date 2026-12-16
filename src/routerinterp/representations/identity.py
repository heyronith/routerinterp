"""Checkpoint/resume identity binding for extraction artifacts."""

from __future__ import annotations

import hashlib
from typing import Any

from routerinterp.datasets.normalize import original_story_hash
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.fidelity.numerical_policy import POLICY_ID
from routerinterp.models.pins import load_huginn_pins
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.spec import DENOISING_POOL, PRIMARY_POOL

TOKENIZER_JSON_SHA256 = (
    "e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944"
)
IDENTITY_KEYS = (
    "model_revision",
    "checkpoint_hash",
    "tokenizer_revision",
    "tokenizer_json_sha256",
    "dataset_hash",
    "extraction_policy_id",
    "pool",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record_text_hash(row: dict[str, Any]) -> str:
    text = row.get("raw_text")
    if not isinstance(text, str) or not text:
        raise ExtractionError("record text is required for identity binding")
    digest = original_story_hash(text)
    recorded = row.get("text_hash")
    if isinstance(recorded, str) and recorded and recorded != digest:
        raise ExtractionError(
            f"record {row.get('record_id')!r} text_hash does not match raw_text"
        )
    return digest


def catalog_text_hashes(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {str(row["record_id"]): record_text_hash(row) for row in rows}


def fixture_checkpoint_hash(*, seed: int, loop_times: int, model_dim: int) -> str:
    payload = f"cpu_fixture:{seed}:{loop_times}:{model_dim}".encode()
    return hashlib.sha256(payload).hexdigest()


def pretrained_identity(*, pool: str) -> dict[str, Any]:
    pins = load_huginn_pins()
    if pool == PRIMARY_POOL:
        dataset_hash = PRIMARY_HASHES["development_hash"]
    elif pool == DENOISING_POOL:
        dataset_hash = PRIMARY_HASHES["denoising_hash"]
    else:
        raise ExtractionError(f"unknown pool {pool!r}")
    return {
        "model_revision": pins.hub_revision,
        "checkpoint_hash": pins.manifest_sha256,
        "checkpoint_id": pins.checkpoint_id,
        "tokenizer_revision": pins.hub_revision,
        "tokenizer_json_sha256": TOKENIZER_JSON_SHA256,
        "dataset_hash": dataset_hash,
        "extraction_policy_id": POLICY_ID,
        "pool": pool,
        "runtime_mode": "pretrained_path_c",
    }


def fixture_identity(
    *,
    pool: str,
    rows: list[dict[str, Any]],
    seed: int = 0,
    loop_times: int = 4,
    model_dim: int = 64,
) -> dict[str, Any]:
    hashes = catalog_text_hashes(rows)
    joined = "\n".join(f"{rid}:{hashes[rid]}" for rid in sorted(hashes))
    return {
        "model_revision": "cpu_fixture",
        "checkpoint_hash": fixture_checkpoint_hash(
            seed=seed, loop_times=loop_times, model_dim=model_dim
        ),
        "checkpoint_id": "cpu_fixture",
        "tokenizer_revision": "cpu_fixture_char",
        "tokenizer_json_sha256": hashlib.sha256(b"cpu_fixture_char").hexdigest(),
        "dataset_hash": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "extraction_policy_id": POLICY_ID,
        "pool": pool,
        "runtime_mode": "cpu_fixture",
        "record_text_hashes": hashes,
    }


def bind_identity(
    identity: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    bound = dict(identity)
    bound["record_text_hashes"] = catalog_text_hashes(rows)
    for key in IDENTITY_KEYS:
        value = bound.get(key)
        if not isinstance(value, str) or not value:
            raise ExtractionError(f"identity missing {key}")
    return bound


def assert_identity_match(
    expected: dict[str, Any],
    observed: dict[str, Any] | None,
) -> None:
    if not isinstance(observed, dict):
        raise ExtractionError("checkpoint is missing identity binding")
    for key in IDENTITY_KEYS:
        if observed.get(key) != expected.get(key):
            raise ExtractionError(
                f"checkpoint identity mismatch on {key}: "
                f"{observed.get(key)!r} != {expected.get(key)!r}"
            )
    expected_hashes = expected.get("record_text_hashes") or {}
    observed_hashes = observed.get("record_text_hashes") or {}
    if expected_hashes != observed_hashes:
        raise ExtractionError("checkpoint record text hashes do not match catalog")
