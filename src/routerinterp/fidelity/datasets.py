"""Pinned public benchmark datasets and deterministic sample selection (T005-S2-D).

Does not download datasets under prepare-only authorization. Pins identify the
exact Hub revisions and selection algorithm so a later activated launch can
verify content hashes before scoring.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Public Hub datasets (EleutherAI / HuggingFace community mirrors used by lm-eval).
HELLASWAG_HF_ID = "Rowan/hellaswag"
HELLASWAG_HF_REVISION = "6774d74db0a963013d28bd9323c32de8dd506038"
HELLASWAG_SPLIT = "validation"
HELLASWAG_N_FULL = 10042

ARC_EASY_HF_ID = "allenai/ai2_arc"
ARC_EASY_HF_CONFIG = "ARC-Easy"
ARC_EASY_HF_REVISION = "210d026faf9955653af961948712990814ba8880"
ARC_EASY_SPLIT = "test"
# Official ARC-Easy test cardinality used by Part I / lm-eval mirrors.
ARC_EASY_N_FULL = 2376

PILOT_N = 100
PILOT_SAMPLE_SEED = 20251214
SELECTION_ALGORITHM = "sha256_rank_v1"


def _rank_key(seed: int, index: int) -> str:
    payload = f"{SELECTION_ALGORITHM}:{seed}:{index}".encode()
    return hashlib.sha256(payload).hexdigest()


def deterministic_sample_indices(
    n_total: int,
    n_select: int,
    *,
    seed: int = PILOT_SAMPLE_SEED,
) -> list[int]:
    """Select ``n_select`` indices from ``[0, n_total)`` by stable SHA-256 rank.

    Lower digest sorts first. Ties are impossible for distinct index strings.
    """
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
    """Content hash of the locked selection plan (not the dataset bytes)."""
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
        "dataset_bytes_hash_status": "deferred_until_download",
        "note": (
            "Content SHA-256 of the downloaded validation shard is verified at "
            "activated launch; prepare-only does not download."
        ),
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
        "dataset_bytes_hash_status": "deferred_until_download",
        "note": (
            "Content SHA-256 of the downloaded ARC-Easy test shard is verified "
            "at activated launch; prepare-only does not download."
        ),
    }


def pinned_benchmark_datasets() -> dict[str, Any]:
    """Full pin document for both pilot benchmarks."""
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
            "do_not_download_under_prepare_only",
            "do_not_alter_selection_seed_or_algorithm",
            "do_not_treat_N100_as_full_benchmark_equivalence",
        ],
    }
