"""CPU tokenizer, alignment and scoring-lock checks. No model forwards."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.r003.spec import (
    AFFECT_LABELS,
    MODEL_REVISION,
    RESPONSE_TOKENS,
    SCORE_CONTINUATION_PREFIX,
    SPECIAL_TOKENS_MAP_SHA256,
    TOKENIZER_CONFIG_SHA256,
    TOKENIZER_JSON_SHA256,
)
from routerinterp.runtime.tokenizer import CheckpointTokenizer


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_tokenizer_dirs() -> list[Path]:
    home = Path.home()
    env = os.environ.get("ROUTERINTERP_TOKENIZER_DIR")
    dirs = []
    if env:
        dirs.append(Path(env))
    dirs.extend(
        [
            Path("/models/moe_huginn/500b/tokenizer"),
            home
            / ".cache/huggingface/hub"
            / "models--IFM--LoopedLM-P1-moe-huginn-500b"
            / "snapshots"
            / MODEL_REVISION
            / "tokenizer",
        ]
    )
    return dirs


def resolve_tokenizer_dir() -> Path:
    for directory in candidate_tokenizer_dirs():
        tok = directory / "tokenizer.json"
        if tok.is_file():
            return directory
    raise PreflightError(
        "pinned tokenizer.json is not available locally; R003 does not download"
    )


def _continuation_ids(
    tokenizer: CheckpointTokenizer, prompt: str, label: str
) -> dict[str, Any]:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False, add_bos=True)
    continuation = f"{SCORE_CONTINUATION_PREFIX}{label}"
    full_ids = tokenizer.encode(
        prompt + continuation, add_special_tokens=False, add_bos=True
    )
    aligned = full_ids[: len(prompt_ids)] == prompt_ids
    cont_ids = full_ids[len(prompt_ids) :]
    return {
        "label": label,
        "continuation": continuation,
        "prompt_is_prefix": aligned,
        "n_continuation_tokens": len(cont_ids),
        "continuation_token_ids": cont_ids,
        "multi_token": len(cont_ids) > 1,
    }


def audit_tokenizer(dataset: dict[str, Any]) -> dict[str, Any]:
    directory = resolve_tokenizer_dir()
    json_sha = _sha256(directory / "tokenizer.json")
    config_sha = _sha256(directory / "tokenizer_config.json")
    special_sha = _sha256(directory / "special_tokens_map.json")
    if json_sha != TOKENIZER_JSON_SHA256:
        raise PreflightError("tokenizer.json hash does not match the pin")
    if config_sha != TOKENIZER_CONFIG_SHA256:
        raise PreflightError("tokenizer_config.json hash does not match the pin")
    if special_sha != SPECIAL_TOKENS_MAP_SHA256:
        raise PreflightError("special_tokens_map.json hash does not match the pin")
    tokenizer = CheckpointTokenizer(directory)
    fixture = json.loads(
        (
            repo_root() / "tests/fixtures/huginn_500b_metadata/config.json"
        ).read_text(encoding="utf-8")
    )
    causal_backend = fixture["model"]["causal_attn_backend"]
    decision = [
        item
        for item in dataset["items"]
        if item["split"] in {"discovery", "held_out"}
    ]
    affect = [
        item for item in dataset["items"] if item["split"] == "affect_association"
    ]
    misaligned = []
    prefix_boundary_merge = []
    capture_indices = []
    suffix_counts = []
    multi_token_labels = {}
    for item in decision:
        prefix_ids = tokenizer.encode(
            item["capture_prefix"], add_special_tokens=False, add_bos=True
        )
        full_ids = tokenizer.encode(
            item["prompt"], add_special_tokens=False, add_bos=True
        )
        if full_ids[: len(prefix_ids)] != prefix_ids:
            misaligned.append(item["item_id"])
        merged = tokenizer.encode(
            item["capture_prefix"] + "STATE_CAPTURE_BOUNDARY",
            add_special_tokens=False,
            add_bos=True,
        )
        if merged[: len(prefix_ids)] != prefix_ids:
            prefix_boundary_merge.append(item["item_id"])
        capture_indices.append(len(prefix_ids) - 1)
        suffix_counts.append(len(full_ids) - len(prefix_ids))
        for label in RESPONSE_TOKENS:
            scored = _continuation_ids(tokenizer, item["prompt"], label)
            multi_token_labels[label] = scored
            if not scored["prompt_is_prefix"] or not scored["multi_token"]:
                raise PreflightError(
                    f"response label {label} failed complete-sequence lock"
                )
    affect_scores = {}
    for item in affect:
        for label in AFFECT_LABELS:
            scored = _continuation_ids(tokenizer, item["prompt"], label)
            affect_scores[label] = scored
            if not scored["prompt_is_prefix"] or scored["n_continuation_tokens"] < 1:
                raise PreflightError(
                    f"affect label {label} failed complete-sequence lock"
                )
    identical_prefix_token_mismatch = 0
    by_prefix: dict[str, set[tuple[int, ...]]] = {}
    for item in decision:
        ids = tuple(
            tokenizer.encode(
                item["capture_prefix"], add_special_tokens=False, add_bos=True
            )
        )
        by_prefix.setdefault(item["capture_prefix"], set()).add(ids)
    identical_prefix_token_mismatch = sum(
        1 for values in by_prefix.values() if len(values) > 1
    )
    ok = (
        not misaligned
        and not prefix_boundary_merge
        and identical_prefix_token_mismatch == 0
        and causal_backend == "flash"
        and tokenizer.bos_token_id == 0
        and tokenizer.eos_token_id == 1
    )
    return {
        "ok": ok,
        "tokenizer_dir_recorded": True,
        "tokenizer_committed_in_git": False,
        "tokenizer_json_sha256": json_sha,
        "tokenizer_config_sha256": config_sha,
        "special_tokens_map_sha256": special_sha,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "vocab_size": tokenizer.vocab_size,
        "causal_attn_backend": causal_backend,
        "n_decision_records_checked": len(decision),
        "misaligned_prefix_item_ids": misaligned,
        "prefix_boundary_merge_item_ids": prefix_boundary_merge,
        "identical_prefixes_with_token_mismatch": identical_prefix_token_mismatch,
        "capture_token_index_min": min(capture_indices),
        "capture_token_index_max": max(capture_indices),
        "suffix_token_count_min": min(suffix_counts),
        "suffix_token_count_max": max(suffix_counts),
        "capture_input_policy": "prefix_only_sequence",
        "capture_reads_full_prompt_decision_token": False,
        "existing_capture_requires_last_token_equals_sequence_end": True,
        "causal_masking_lock": (
            "Capture forwards receive only the capture prefix plus BOS. "
            "Suffix tokens are absent, so they cannot enter the capture "
            "state. The pinned config uses causal_attn_backend=flash."
        ),
        "response_scoring": {
            "method": "complete_continuation_sequence_nll",
            "reuse": (
                "routerinterp.fidelity.scoring.continuation_token_nll and "
                "routerinterp.fidelity.hellaswag.score_choice_tokens"
            ),
            "continuation_prefix": SCORE_CONTINUATION_PREFIX,
            "first_token_only_forbidden": True,
            "decision_labels": multi_token_labels,
            "affect_labels": affect_scores,
        },
        "model_forwards": 0,
        "weights_loaded": False,
    }
