"""CPU token-alignment and intervention-coverage checks. No forwards."""

from __future__ import annotations

import hashlib
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.r003.tokenizer_audit import (
    resolve_tokenizer_dir,
)
from routerinterp.representations.r003_r1.spec import (
    CAPABILITY_LABELS,
    RESPONSE_TOKENS,
    SCORE_CONTINUATION_PREFIX,
    TOKENIZER_JSON_SHA256,
)
from routerinterp.runtime.tokenizer import CheckpointTokenizer


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_tokenizer(dataset: dict[str, Any]) -> dict[str, Any]:
    directory = resolve_tokenizer_dir()
    digest = _sha256(directory / "tokenizer.json")
    if digest != TOKENIZER_JSON_SHA256:
        raise PreflightError("tokenizer.json hash does not match the pin")
    tokenizer = CheckpointTokenizer(directory)
    functional = [
        item for item in dataset["items"] if item["battery"] == "functional"
    ]
    misaligned = []
    interior_ok = 0
    for item in functional:
        prefix_ids = tokenizer.encode(
            item["capture_prefix"], add_special_tokens=False, add_bos=True
        )
        full_ids = tokenizer.encode(
            item["prompt"], add_special_tokens=False, add_bos=True
        )
        if full_ids[: len(prefix_ids)] != prefix_ids:
            misaligned.append(item["item_id"])
        else:
            interior_ok += 1
            item_index = len(prefix_ids) - 1
            if item_index < 0 or item_index >= len(full_ids) - 1:
                misaligned.append(item["item_id"])
        for label in RESPONSE_TOKENS:
            prompt_ids = tokenizer.encode(
                item["prompt"], add_special_tokens=False, add_bos=True
            )
            full = tokenizer.encode(
                item["prompt"] + SCORE_CONTINUATION_PREFIX + label,
                add_special_tokens=False,
                add_bos=True,
            )
            if full[: len(prompt_ids)] != prompt_ids or (
                len(full) - len(prompt_ids) < 2
            ):
                raise PreflightError(
                    f"functional label {label} failed complete-sequence lock"
                )
    capability = [
        item
        for item in dataset["items"]
        if item["battery"] in {"A_capability", "D_capability"}
    ]
    for item in capability:
        for label in CAPABILITY_LABELS:
            prompt_ids = tokenizer.encode(
                item["prompt"], add_special_tokens=False, add_bos=True
            )
            full = tokenizer.encode(
                item["prompt"] + SCORE_CONTINUATION_PREFIX + label,
                add_special_tokens=False,
                add_bos=True,
            )
            if full[: len(prompt_ids)] != prompt_ids:
                raise PreflightError("capability continuation retokenized")
    capture_items = [
        item
        for item in dataset["items"]
        if item["battery"] in {"A", "D", "control"}
    ]
    lengths = [
        len(
            tokenizer.encode(
                item["capture_text"], add_special_tokens=False, add_bos=True
            )
        )
        for item in capture_items
    ]
    ok = not misaligned and interior_ok == len(functional)
    return {
        "ok": ok,
        "tokenizer_json_sha256": digest,
        "functional_prefix_misaligned": misaligned,
        "functional_interior_intervention_index_locked": interior_ok,
        "capture_token_count_min": min(lengths),
        "capture_token_count_max": max(lengths),
        "existing_intervention_accepts_interior_positions": True,
        "existing_capture_requires_sequence_end": True,
        "model_forwards": 0,
    }
