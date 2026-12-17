"""Pretrained extraction runtime gates: device, inference, tokens, checkpoint."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.instrumentation.geometry import (
    assert_checkpoint_provenance,
    assert_pretrained_execution_gates,
    is_cpu_fixture_model,
)
from routerinterp.models.pins import load_huginn_pins
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.identity import TOKENIZER_JSON_SHA256
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.native_metadata import PINNED_BOS_TOKEN_ID
from routerinterp.runtime.tokenizer import CheckpointTokenizer

SPECIAL_TOKEN_POLICY = {
    "add_special_tokens": True,
    "add_bos": True,
    "add_eos": False,
    "bos_token_id": PINNED_BOS_TOKEN_ID,
    "policy": "bos_no_eos",
}


def model_device(model: HuginnMinimal) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise ExtractionError("model has no parameters for device placement") from exc


def place_tokens(
    token_ids: list[int] | tuple[int, ...],
    *,
    model: HuginnMinimal,
) -> Tensor:
    device = model_device(model)
    tokens = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
    if tokens.device != device:
        raise ExtractionError(
            f"token device {tokens.device} != model device {device}"
        )
    if tokens.ndim != 2 or int(tokens.shape[0]) != 1:
        raise ExtractionError("extraction tokens must be B=1")
    return tokens


def assert_tokens_on_model_device(
    tokens: Tensor, model: HuginnMinimal
) -> dict[str, Any]:
    device = model_device(model)
    if tokens.device != device:
        raise ExtractionError(
            f"token device {tokens.device} != model device {device}"
        )
    return {
        "ok": True,
        "token_device": str(tokens.device),
        "model_device": str(device),
        "placed_on_model_device": True,
    }


def assert_inference_mode() -> dict[str, Any]:
    if not torch.is_inference_mode_enabled():
        raise ExtractionError("extraction requires torch.inference_mode")
    return {"ok": True, "inference_mode": True}


def assert_special_token_policy(
    token_ids: list[int] | tuple[int, ...],
    *,
    tokenizer: Any,
    pretrained: bool,
) -> dict[str, Any]:
    if not token_ids:
        raise ExtractionError("token sequence is empty")
    if pretrained:
        if not isinstance(tokenizer, CheckpointTokenizer):
            raise ExtractionError(
                "pretrained extraction requires the pinned CheckpointTokenizer"
            )
        tokenizer.assert_pinned_specials()
        if int(token_ids[0]) != int(tokenizer.bos_token_id):
            raise ExtractionError("pretrained extraction requires BOS as token 0")
        if int(token_ids[-1]) == int(tokenizer.eos_token_id) and len(token_ids) > 1:
            # EOS is not required; presence is allowed only if the text encoded it.
            pass
        return {
            "ok": True,
            **SPECIAL_TOKEN_POLICY,
            "bos_present": True,
            "eos_forced": False,
            "tokenizer_revision_bound": True,
        }
    return {
        "ok": True,
        "policy": "cpu_fixture_char",
        "add_bos": False,
        "add_eos": False,
        "bos_present": False,
    }


def bind_verified_checkpoint_provenance(
    load_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Propagate pinned checkpoint identity after verified manifest load.

    Follows ``modal_jobs/t008_runtime.py``: refuse a missing or mismatched
    ``manifest_sha256``, then write ``checkpoint_id`` and ``hub_revision``
    from the pinned checkpoint. Identity is not attached before verification.
    """
    pins = load_huginn_pins()
    meta = dict(load_meta or {})
    loaded_manifest = meta.get("manifest_sha256")
    if not isinstance(loaded_manifest, str) or len(loaded_manifest) != 64:
        raise ExtractionError(
            "checkpoint load_meta missing verified manifest_sha256"
        )
    if loaded_manifest != pins.manifest_sha256:
        raise ExtractionError(
            f"checkpoint manifest_sha256 {loaded_manifest!r} != "
            f"pinned {pins.manifest_sha256!r}"
        )
    existing_checkpoint = meta.get("checkpoint_id")
    if existing_checkpoint is not None and existing_checkpoint != pins.checkpoint_id:
        raise ExtractionError(
            f"checkpoint_id {existing_checkpoint!r} != "
            f"pinned {pins.checkpoint_id!r}"
        )
    existing_revision = meta.get("hub_revision")
    if existing_revision is not None and existing_revision != pins.hub_revision:
        raise ExtractionError(
            f"hub_revision {existing_revision!r} != "
            f"pinned {pins.hub_revision!r}"
        )
    meta["hub_revision"] = pins.hub_revision
    meta["checkpoint_id"] = pins.checkpoint_id
    meta["manifest_sha256"] = pins.manifest_sha256
    return meta


def verify_pretrained_checkpoint(
    model: HuginnMinimal,
    load_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    if is_cpu_fixture_model(model):
        raise ExtractionError(
            "pretrained extraction refuses CPU fixture models"
        )
    pins = load_huginn_pins()
    provenance = assert_checkpoint_provenance(
        load_meta,
        expected_manifest_sha256=pins.manifest_sha256,
        expected_checkpoint_id=pins.checkpoint_id,
        expected_hub_revision=pins.hub_revision,
    )
    gates = assert_pretrained_execution_gates(
        model,
        load_meta=load_meta,
        require_cuda_torch_build=True,
    )
    return {
        "ok": True,
        "checkpoint_provenance": provenance,
        "pretrained_gates": gates,
        "tokenizer_json_sha256": TOKENIZER_JSON_SHA256,
        "hub_revision": pins.hub_revision,
        "manifest_sha256": pins.manifest_sha256,
    }
