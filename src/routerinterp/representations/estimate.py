"""Updated T010 extraction cost estimates. Planning only; no GPU launch."""

from __future__ import annotations

from typing import Any

from routerinterp.datasets.isolation import denoising_path, development_path
from routerinterp.datasets.t009_construct import (
    ARCHIVED_DISCOVERY_LENGTH_STATS,
    discovery_length_stats,
)
from routerinterp.execution.budget import ResourceSpec, estimate_cost
from routerinterp.representations.catalog import (
    load_denoising_catalog,
    load_primary_discovery_catalog,
    narrative_text,
)
from routerinterp.representations.job import (
    full_resource_envelope,
    smoke_resource_envelope,
)
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    HOOKED_TOKENS_PER_SEC,
    L40S_USD_PER_HOUR,
    N_DENOISING_NEUTRALS,
    N_EXTRACT_TOTAL,
    N_PRIMARY_DISCOVERY,
    OVERHEAD_MULTIPLIER,
    PLANNING_TOKENS_PER_NARRATIVE,
    PROPOSED_FULL_RUN_CEILING_USD,
    PROPOSED_SMOKE_CEILING_USD,
    SMOKE_N_DENOISING,
    SMOKE_N_PRIMARY,
    SMOKE_PRIMARY_CATEGORIES,
    SMOKE_RUN_ID,
    TASK_LABEL,
)
from routerinterp.representations.tokenize import tokenize_narrative


def _length_summary(lengths: list[int]) -> dict[str, Any]:
    ordered = sorted(lengths)
    n = len(ordered)
    return {
        "n": n,
        "min": ordered[0],
        "median": ordered[n // 2],
        "max": ordered[-1],
        "mean": sum(ordered) / n,
        "total": sum(ordered),
        "truncated": False,
        "silent_truncation": False,
    }


def measure_discovery_token_lengths(tokenizer: Any) -> dict[str, Any] | None:
    """Measure actual discovery token lengths when local records exist."""
    if not development_path().is_file() or not denoising_path().is_file():
        return None
    primary = load_primary_discovery_catalog(require_full_count=True)
    denoising = load_denoising_catalog(require_full_count=True)
    primary_len = [
        tokenize_narrative(
            narrative_text(row),
            tokenizer,
            max_positions=8192,
            tokenizer_id="pinned_huginn",
        ).n_tokens
        for row in primary
    ]
    denoising_len = [
        tokenize_narrative(
            narrative_text(row),
            tokenizer,
            max_positions=8192,
            tokenizer_id="pinned_huginn",
        ).n_tokens
        for row in denoising
    ]
    return {
        "source": "pinned_tokenizer_discovery_only",
        "test_narratives_accessed": False,
        "primary": _length_summary(primary_len),
        "denoising": _length_summary(denoising_len),
        "combined_total_tokens": sum(primary_len) + sum(denoising_len),
        "n_primary": len(primary_len),
        "n_denoising": len(denoising_len),
        "primary_record_ids": [str(row["record_id"]) for row in primary],
        "denoising_record_ids": [str(row["record_id"]) for row in denoising],
        "primary_rows": [
            {
                "record_id": str(row["record_id"]),
                "research_category": row.get("research_category"),
                "n_tokens": n_tok,
            }
            for row, n_tok in zip(primary, primary_len, strict=True)
        ],
        "denoising_rows": [
            {
                "record_id": str(row["record_id"]),
                "n_tokens": n_tok,
            }
            for row, n_tok in zip(denoising, denoising_len, strict=True)
        ],
    }


def select_smoke_sample(
    primary_rows: list[dict[str, Any]],
    denoising_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic smoke set covering required discovery categories."""
    chosen: list[dict[str, Any]] = []
    for category in SMOKE_PRIMARY_CATEGORIES:
        matches = [
            row
            for row in primary_rows
            if row.get("research_category") == category
        ]
        if not matches:
            raise ValueError(f"smoke sample missing category {category}")
        matches = sorted(matches, key=lambda row: str(row["record_id"]))
        chosen.append(matches[0])
    denoising = sorted(denoising_rows, key=lambda row: str(row["record_id"]))
    if len(denoising) < SMOKE_N_DENOISING:
        raise ValueError("smoke sample requires two denoising neutrals")
    return {
        "primary": chosen,
        "denoising": denoising[:SMOKE_N_DENOISING],
        "primary_record_ids": [str(row["record_id"]) for row in chosen],
        "denoising_record_ids": [
            str(row["record_id"]) for row in denoising[:SMOKE_N_DENOISING]
        ],
        "primary_categories": [row.get("research_category") for row in chosen],
        "n_primary": len(chosen),
        "n_denoising": SMOKE_N_DENOISING,
    }


def _usd_from_tokens(total_tokens: float) -> dict[str, float]:
    gpu_seconds = float(total_tokens) / HOOKED_TOKENS_PER_SEC
    gpu_hours = gpu_seconds / 3600.0
    gpu_only = gpu_hours * L40S_USD_PER_HOUR
    with_overhead = gpu_only * OVERHEAD_MULTIPLIER
    return {
        "gpu_seconds": gpu_seconds,
        "runtime_with_overhead_s": gpu_seconds * OVERHEAD_MULTIPLIER,
        "compute_usd_gpu_only": gpu_only,
        "compute_usd_with_overhead": with_overhead,
    }


def extraction_resource_spec(*, max_runtime_seconds: float) -> ResourceSpec:
    return ResourceSpec(
        cpu_cores=8.0,
        memory_gib=48.0,
        gpu="L40S",
        max_runtime_seconds=float(max_runtime_seconds),
        startup_overhead_seconds=300.0,
        scaledown_window_seconds=10.0,
        startup_timeout_seconds=300.0,
        storage_gib_months=0.0,
        network_egress_gib=0.5,
        max_containers=1,
        min_containers=0,
        retries=0,
    )


def smoke_token_budget(token_lengths: dict[str, Any] | None) -> dict[str, Any]:
    envelope = smoke_resource_envelope()
    if token_lengths is None:
        n = SMOKE_N_PRIMARY + SMOKE_N_DENOISING
        tokens = n * PLANNING_TOKENS_PER_NARRATIVE
        source = "planning_256_tokens"
        primary_ids: list[str] = []
        denoising_ids: list[str] = []
        categories: list[str] = list(SMOKE_PRIMARY_CATEGORIES)
    else:
        sample = select_smoke_sample(
            token_lengths["primary_rows"],
            token_lengths["denoising_rows"],
        )
        primary_ids = list(sample["primary_record_ids"])
        denoising_ids = list(sample["denoising_record_ids"])
        categories = list(sample["primary_categories"])
        length_by_id = {
            str(row["record_id"]): int(row["n_tokens"])
            for row in token_lengths["primary_rows"] + token_lengths["denoising_rows"]
        }
        tokens = sum(length_by_id[rid] for rid in primary_ids + denoising_ids)
        source = "sampled_discovery_token_lengths_bos_no_eos"
    cost = _usd_from_tokens(tokens)
    return {
        "run_id": SMOKE_RUN_ID,
        "n_primary": SMOKE_N_PRIMARY,
        "n_denoising": SMOKE_N_DENOISING,
        "primary_record_ids": primary_ids,
        "denoising_record_ids": denoising_ids,
        "primary_categories": categories,
        "token_source": source,
        "planning_tokens": tokens,
        **cost,
        "resource_envelope": envelope,
        "complete_envelope_usd": envelope["total_usd"],
        "within_proposed_ceiling": float(envelope["total_usd"])
        <= PROPOSED_SMOKE_CEILING_USD + 1e-12,
        "executed": False,
        "gpu_jobs_executed": False,
        "proposed_ceiling_usd": PROPOSED_SMOKE_CEILING_USD,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
    }


def updated_full_run_estimate(
    token_lengths: dict[str, Any] | None,
) -> dict[str, Any]:
    word_stats = discovery_length_stats()
    if token_lengths is None:
        total_tokens = N_EXTRACT_TOTAL * PLANNING_TOKENS_PER_NARRATIVE
        token_basis = "planning_256_tokens_per_narrative"
        length_source = word_stats.get("source", "archived_or_local_words")
    else:
        total_tokens = int(token_lengths["combined_total_tokens"])
        token_basis = "actual_pinned_tokenizer_lengths_no_truncation"
        length_source = token_lengths["source"]
    cost = _usd_from_tokens(total_tokens)
    spec = extraction_resource_spec(
        max_runtime_seconds=max(1800.0, cost["runtime_with_overhead_s"] * 2.0)
    )
    envelope = estimate_cost(spec)
    return {
        "task": TASK_LABEL,
        "execution_authorized": False,
        "gpu_jobs_executed": False,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "discovery_only": True,
        "test_narratives_accessed": False,
        "n_primary": N_PRIMARY_DISCOVERY,
        "n_denoising": N_DENOISING_NEUTRALS,
        "n_extract_narratives": N_EXTRACT_TOTAL,
        "token_basis": token_basis,
        "length_source": length_source,
        "total_tokens": total_tokens,
        "planning_tokens_per_narrative": PLANNING_TOKENS_PER_NARRATIVE,
        "word_stats": word_stats,
        "archived_word_stats": ARCHIVED_DISCOVERY_LENGTH_STATS,
        "measured_token_lengths": (
            {
                "primary": token_lengths["primary"],
                "denoising": token_lengths["denoising"],
                "combined_total_tokens": token_lengths["combined_total_tokens"],
            }
            if token_lengths is not None
            else None
        ),
        "throughput_basis": {
            "source": "execution_records/t008_b/throughput_memory.json",
            "hooked_tokens_per_sec": HOOKED_TOKENS_PER_SEC,
            "gpu": "L40S",
            "seq_len_measured": 128,
        },
        **cost,
        "proposed_ceiling_usd": PROPOSED_FULL_RUN_CEILING_USD,
        "l40s_usd_per_hour": L40S_USD_PER_HOUR,
        "overhead_multiplier": OVERHEAD_MULTIPLIER,
        "full_authorized_runtime_envelope": full_resource_envelope(),
        "legacy_token_envelope": {
            "max_runtime_seconds": spec.max_runtime_seconds,
            "estimated_total_usd": envelope.total_usd,
            "gpu": spec.gpu,
            "batch_size": 1,
        },
        "smoke": smoke_token_budget(token_lengths),
        "full_run_disabled": False,
        "note": (
            "Updated planning estimate only. T010-A-R2 implements the "
            "executable runner and does not execute pretrained extraction."
        ),
    }
