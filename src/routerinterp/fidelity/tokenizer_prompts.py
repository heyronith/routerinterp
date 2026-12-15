"""Pinned-tokenizer length selection for differential prompts (ITR-01-R1-A).

Replaces whitespace heuristics. Ensures natural-text coverage across bins
16 / 32 / 64 / 128 / 256 tokens (exact tokenizer lengths).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import acquire_arc_easy, acquire_hellaswag
from routerinterp.fidelity.frozen_expert import (
    arc_easy_choices,
    arc_easy_context,
    parse_arc_easy_row,
)
from routerinterp.fidelity.hellaswag import parse_hellaswag_row
from routerinterp.runtime.tokenizer import CheckpointTokenizer

SEQ_BINS = (16, 32, 64, 128, 256)
STUDY_SEED = 20261214
N_PROMPTS_TARGET = 64


def _tokenizer_dir_ready(path: Path) -> bool:
    return (
        (path / "tokenizer.json").is_file()
        and (path / "tokenizer_config.json").is_file()
        and (path / "special_tokens_map.json").is_file()
    )


def ensure_pinned_tokenizer(
    *,
    dest: Path | None = None,
) -> CheckpointTokenizer:
    """Resolve the pinned Huginn tokenizer locally or fetch metadata-only from Hub.

    Downloads ``tokenizer/`` JSON files only (no model weights). Used by CI so
    tokenizer-length prompt tests keep full coverage without a pre-seeded volume.
    """
    candidates = [
        Path("/tmp/itr01_tokenizer/tokenizer"),
        repo_root() / "execution_records" / "itr01_r1" / "tokenizer",
        Path.home() / ".cache" / "routerinterp" / "huginn_tokenizer",
    ]
    if dest is not None:
        candidates.insert(0, Path(dest))
    for path in candidates:
        if _tokenizer_dir_ready(path):
            return CheckpointTokenizer(path)

    from huggingface_hub import hf_hub_download

    from routerinterp.models.pins import load_huginn_pins

    pins = load_huginn_pins()
    tok_dir = Path(dest) if dest is not None else candidates[-1]
    tok_dir.mkdir(parents=True, exist_ok=True)
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        cached = hf_hub_download(
            repo_id=pins.hub_id,
            filename=f"tokenizer/{filename}",
            revision=pins.hub_revision,
        )
        target = tok_dir / filename
        if not target.is_file():
            target.write_bytes(Path(cached).read_bytes())
    if not _tokenizer_dir_ready(tok_dir):
        raise FileNotFoundError(
            f"failed to materialize pinned tokenizer under {tok_dir}"
        )
    return CheckpointTokenizer(tok_dir)


def default_tokenizer() -> CheckpointTokenizer:
    return ensure_pinned_tokenizer()


def tokenize_length(tokenizer: CheckpointTokenizer, text: str) -> int:
    """Token count with upstream BOS (no EOS), matching eval encode semantics."""
    return len(tokenizer.encode(text, add_bos=True, add_eos=False))


def truncate_to_bin(
    tokenizer: CheckpointTokenizer,
    text: str,
    bin_len: int,
) -> tuple[str, list[int], int]:
    """Natural-text prefix truncated to exactly ``bin_len`` tokens (with BOS)."""
    ids = tokenizer.encode(text, add_bos=True, add_eos=False)
    if len(ids) < bin_len:
        raise ValueError(f"text has {len(ids)} tokens; cannot fill bin {bin_len}")
    clipped = ids[:bin_len]
    body = clipped[1:] if clipped and clipped[0] == tokenizer.bos_token_id else clipped
    decoded = tokenizer.decode(body, skip_special_tokens=True)
    return decoded, clipped, len(clipped)


def _row_text(source: str, row: dict[str, Any], index: int) -> tuple[str, str]:
    """Build natural-text prompts long enough to cover the 256-token bin.

    HellaSwag uses context plus all endings (still benchmark natural text) so
    prefixes can be truncated to exact bin lengths including 256.
    """
    if source == "hellaswag_validation":
        ex = parse_hellaswag_row(row, index=index)
        text = f"{ex.ctx_a} {ex.ctx_b} {' '.join(ex.endings)}".strip()
        return text, ex.item_id
    ex = parse_arc_easy_row(row, index=index)
    choices = " ".join(arc_easy_choices(ex))
    text = f"{arc_easy_context(ex)} {choices}".strip()
    return text, ex.item_id


def select_tokenizer_length_prompts(
    *,
    tokenizer: CheckpointTokenizer | None = None,
    n_target: int = N_PROMPTS_TARGET,
    seed: int = STUDY_SEED,
    bins: tuple[int, ...] = SEQ_BINS,
) -> dict[str, Any]:
    """Deterministic ~64 natural prompts with pinned-tokenizer length bins.

    Tokenizes on demand in deterministic hash order until each bin is filled,
    then tops up to ``n_target``. Avoids full-corpus tokenization.
    """
    tok = tokenizer or default_tokenizer()
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_rows = [
        json.loads(line)
        for line in Path(hs_meta["normalized_jsonl"]).read_text().splitlines()
        if line.strip()
    ]
    arc_rows = [
        json.loads(line)
        for line in Path(arc_meta["normalized_jsonl"]).read_text().splitlines()
        if line.strip()
    ]

    # Deterministic candidate order (source, index) by hash.
    catalog: list[tuple[str, int]] = [
        ("hellaswag_validation", i) for i in range(len(hs_rows))
    ]
    catalog += [("arc_easy_test", i) for i in range(len(arc_rows))]
    catalog.sort(
        key=lambda t: hashlib.sha256(f"{seed}:{t[0]}:{t[1]}".encode()).hexdigest()
    )

    per_bin = max(1, n_target // len(bins))
    selected: list[dict[str, Any]] = []
    coverage: dict[int, int] = {b: 0 for b in bins}
    token_cache: dict[tuple[str, int], tuple[str, str, int]] = {}

    def _load(source: str, index: int) -> tuple[str, str, int]:
        key = (source, index)
        if key in token_cache:
            return token_cache[key]
        row = hs_rows[index] if source == "hellaswag_validation" else arc_rows[index]
        text, item_id = _row_text(source, row, index)
        n_tok = tokenize_length(tok, text)
        token_cache[key] = (text, item_id, n_tok)
        return token_cache[key]

    def _append(source: str, index: int, bin_id: int) -> bool:
        text, item_id, n_full = _load(source, index)
        if n_full < bin_id:
            return False
        if any(
            s["source"] == source and s["index"] == index and s["seq_bin"] == bin_id
            for s in selected
        ):
            return False
        clipped_text, ids, n_tok = truncate_to_bin(tok, text, bin_id)
        assert n_tok == bin_id
        selected.append(
            {
                "source": source,
                "index": index,
                "item_id": item_id,
                "text": clipped_text,
                "token_ids": ids,
                "n_tokens": n_tok,
                "n_tokens_full": n_full,
                "seq_bin": bin_id,
                "length_protocol": "pinned_tokenizer_exact_bin",
                "sealed_test_partition": False,
            }
        )
        coverage[bin_id] += 1
        return True

    # Fill each bin first (guarantees 256 coverage when corpus allows).
    for bin_id in bins:
        for source, index in catalog:
            if coverage[bin_id] >= per_bin:
                break
            _append(source, index, bin_id)

    # Top up to n_target using largest feasible bin per remaining item.
    if len(selected) < n_target:
        for source, index in catalog:
            if len(selected) >= n_target:
                break
            text, item_id, n_full = _load(source, index)
            if n_full < min(bins):
                continue
            bin_id = max(b for b in bins if b <= n_full)
            _append(source, index, bin_id)

    selected = selected[:n_target]
    coverage = {b: 0 for b in bins}
    for s in selected:
        coverage[int(s["seq_bin"])] += 1

    digest = hashlib.sha256(
        json.dumps(
            [
                {
                    "s": s["source"],
                    "i": s["index"],
                    "b": s["seq_bin"],
                    "n": s["n_tokens"],
                }
                for s in selected
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()

    all_bins_covered = all(coverage[b] >= 1 for b in bins)
    return {
        "n": len(selected),
        "n_target": n_target,
        "seed": seed,
        "seq_bins": list(bins),
        "coverage_by_bin": coverage,
        "all_bins_covered": all_bins_covered,
        "includes_256": coverage.get(256, 0) >= 1,
        "length_protocol": "pinned_tokenizer_exact_bin",
        "whitespace_heuristic_removed": True,
        "tokenizer_dir": str(tok.tokenizer_dir),
        "n_tokenized": len(token_cache),
        "selection_sha256": digest,
        "sealed_test_partition_accessed": False,
        "sources": {
            "hellaswag": hs_meta["normalized_sha256"],
            "arc_easy": arc_meta["normalized_sha256"],
        },
        "prompts": selected,
        "ok": len(selected) >= min(48, n_target) and all_bins_covered,
    }
