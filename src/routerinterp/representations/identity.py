"""Checkpoint/resume identity binding for extraction artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from routerinterp.datasets.normalize import original_story_hash
from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.datasets.vad import EXPECTED_LEXICON_SHA256
from routerinterp.fidelity.numerical_policy import POLICY_ID
from routerinterp.models.pins import load_huginn_pins
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.spec import (
    DENOISING_POOL,
    FULL_MAX_RUNTIME_SECONDS,
    FULL_RUN_DISABLED,
    PINNED_GPU,
    PINNED_IMAGE_ID,
    PINNED_TORCH_CUDA,
    PRIMARY_POOL,
    SCIENTIFIC_BATCH_SIZE,
    SMOKE_MAX_RUNTIME_SECONDS,
    locked_extraction_policy,
)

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
    "vad_lexicon_sha256",
    "vad_lexicon_status",
    "execution_config_sha256",
)
ABSENT_LEXICON_SHA256 = "absent"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_canonical(payload: Any) -> str:
    data = (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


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


def fixture_lexicon_fingerprint(
    lexicon: dict[str, tuple[float, float, float]] | None,
) -> str:
    if lexicon is None:
        return ABSENT_LEXICON_SHA256
    items = [
        [term, float(vals[0]), float(vals[1]), float(vals[2])]
        for term, vals in sorted(lexicon.items())
    ]
    return sha256_canonical(items)


def vad_provenance(
    *,
    allow_cpu_fixture: bool,
    caller_lexicon: dict[str, tuple[float, float, float]] | None,
    loaded_lexicon: dict[str, tuple[float, float, float]] | None,
) -> dict[str, str]:
    if allow_cpu_fixture and caller_lexicon is not None:
        return {
            "vad_lexicon_status": "cpu_fixture",
            "vad_lexicon_sha256": fixture_lexicon_fingerprint(caller_lexicon),
        }
    if loaded_lexicon is None:
        return {
            "vad_lexicon_status": "absent",
            "vad_lexicon_sha256": ABSENT_LEXICON_SHA256,
        }
    return {
        "vad_lexicon_status": "verified",
        "vad_lexicon_sha256": EXPECTED_LEXICON_SHA256,
    }


def execution_config_record(*, allow_cpu_fixture: bool) -> dict[str, Any]:
    policy = locked_extraction_policy()
    if allow_cpu_fixture:
        return {
            "runtime_mode": "cpu_fixture",
            "policy_id": POLICY_ID,
            "dtype": "float32",
            "batch_size": SCIENTIFIC_BATCH_SIZE,
            "special_token_policy": "cpu_fixture_char",
            "add_bos": False,
            "add_eos": False,
            "gpu": None,
            "pinned_image_id": PINNED_IMAGE_ID,
            "torch_cuda_pin": PINNED_TORCH_CUDA,
            "capture_site": policy["capture_site"],
            "inference_mode_required": True,
        }
    return {
        "runtime_mode": "pretrained_path_c",
        "policy_id": POLICY_ID,
        "path_id": policy["path_id"],
        "dtype": policy["dtype"],
        "batch_size": SCIENTIFIC_BATCH_SIZE,
        "special_token_policy": "bos_no_eos",
        "add_bos": True,
        "add_eos": False,
        "gpu": PINNED_GPU,
        "pinned_image_id": PINNED_IMAGE_ID,
        "torch_cuda_pin": PINNED_TORCH_CUDA,
        "capture_site": policy["capture_site"],
        "physical_layer": policy["physical_layer"],
        "n_recurrences": policy["n_recurrences"],
        "inference_mode_required": True,
        "smoke_max_runtime_seconds": SMOKE_MAX_RUNTIME_SECONDS,
        "run_max_runtime_seconds": (
            SMOKE_MAX_RUNTIME_SECONDS
            if FULL_RUN_DISABLED
            else FULL_MAX_RUNTIME_SECONDS
        ),
    }


def attach_execution_binding(
    identity: dict[str, Any],
    *,
    vad: dict[str, str],
    execution_config: dict[str, Any],
) -> dict[str, Any]:
    bound = dict(identity)
    bound["vad_lexicon_status"] = vad["vad_lexicon_status"]
    bound["vad_lexicon_sha256"] = vad["vad_lexicon_sha256"]
    bound["execution_config"] = dict(execution_config)
    bound["execution_config_sha256"] = sha256_canonical(execution_config)
    return bound


def pretrained_identity(*, pool: str) -> dict[str, Any]:
    pins = load_huginn_pins()
    if pool == PRIMARY_POOL:
        dataset_hash = PRIMARY_HASHES["development_hash"]
    elif pool == DENOISING_POOL:
        dataset_hash = PRIMARY_HASHES["denoising_hash"]
    else:
        raise ExtractionError(f"unknown pool {pool!r}")
    identity = {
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
    return attach_execution_binding(
        identity,
        vad=vad_provenance(
            allow_cpu_fixture=False,
            caller_lexicon=None,
            loaded_lexicon=None,
        ),
        execution_config=execution_config_record(allow_cpu_fixture=False),
    )


def fixture_identity(
    *,
    pool: str,
    rows: list[dict[str, Any]],
    seed: int = 0,
    loop_times: int = 4,
    model_dim: int = 64,
    lexicon: dict[str, tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    hashes = catalog_text_hashes(rows)
    joined = "\n".join(f"{rid}:{hashes[rid]}" for rid in sorted(hashes))
    caller = {} if lexicon is None else lexicon
    identity = {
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
    return attach_execution_binding(
        identity,
        vad=vad_provenance(
            allow_cpu_fixture=True,
            caller_lexicon=caller,
            loaded_lexicon=None,
        ),
        execution_config=execution_config_record(allow_cpu_fixture=True),
    )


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
