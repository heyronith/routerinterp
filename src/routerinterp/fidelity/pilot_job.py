"""Shared behavioral-pilot job body (local fixtures + remote Modal) — T005-S2-D-R1.

Does not launch Modal. Used by ``modal_jobs.pilot_runtime`` and local mocked
execution-path tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from routerinterp.fidelity.cache_boundary import (
    BOUNDARY_COMPLETED_RECURRENCES,
    validate_h1_and_h2_at_boundary4,
)
from routerinterp.fidelity.datasets import (
    PILOT_N,
    acquire_pilot_datasets,
    load_normalized_jsonl,
    select_normalized_rows,
)
from routerinterp.fidelity.frozen_expert import (
    evaluate_arc_easy_frozen_delta,
    parse_arc_easy_row,
)
from routerinterp.fidelity.hellaswag import (
    EncodeTokenizer,
    evaluate_hellaswag,
    parse_hellaswag_row,
)
from routerinterp.fidelity.reporting import (
    pilot_report_bundle,
    verify_paired_item_alignment,
)
from routerinterp.runtime.huginn import HuginnMinimal


def accept_pilot_remote_result(
    remote_result: dict[str, Any] | None,
    *,
    expected_n: int = PILOT_N,
) -> None:
    """Raise if remote pilot result fails acceptance (incl. missing benchmarks)."""
    if not isinstance(remote_result, dict):
        raise RuntimeError(f"remote pilot job returned non-dict: {remote_result!r}")
    if remote_result.get("status") != "ok":
        raise RuntimeError(f"remote pilot job failed: {remote_result!r}")
    checks = remote_result.get("acceptance_checks") or {}
    if not checks.get("all_passed"):
        raise RuntimeError(f"remote pilot acceptance checks failed: {checks!r}")
    bench = remote_result.get("benchmark_results")
    if not isinstance(bench, dict):
        raise RuntimeError("remote pilot missing benchmark_results")
    hs = bench.get("hellaswag")
    arc = bench.get("arc_easy")
    if not isinstance(hs, dict) or int(hs.get("n") or 0) != expected_n:
        raise RuntimeError(
            f"remote pilot HellaSwag must have n={expected_n}; got {hs!r}"
        )
    if not isinstance(arc, dict) or arc.get("delta_pp") is None:
        raise RuntimeError("remote pilot missing ARC-Easy benchmark results")
    arc_n = int((arc.get("baseline") or {}).get("n") or 0)
    if arc_n != expected_n:
        raise RuntimeError(
            f"remote pilot ARC-Easy must have n={expected_n}; got {arc_n}"
        )
    hs_ids = [d.get("item_id") for d in (hs.get("details") or [])]
    if len(hs_ids) != expected_n or len(set(hs_ids)) != expected_n:
        raise RuntimeError(f"HellaSwag must preserve {expected_n} unique item IDs")
    b_details = list((arc.get("baseline") or {}).get("details") or [])
    arc_ids = [d.get("item_id") for d in b_details]
    if len(arc_ids) != expected_n or len(set(arc_ids)) != expected_n:
        raise RuntimeError(f"ARC-Easy must preserve {expected_n} unique item IDs")
    boundary = remote_result.get("cache_boundary_bundle") or {}
    if not boundary.get("ok"):
        raise RuntimeError(f"remote H1/H2/routing boundary checks failed: {boundary!r}")
    h1 = boundary.get("h1_cache_boundary") or {}
    h2 = boundary.get("h2_cache_boundary") or {}
    if not h1.get("routing_key_completeness_ok"):
        raise RuntimeError(f"H1 routing-key completeness failed: {h1!r}")
    if not h2.get("routing_key_completeness_ok"):
        raise RuntimeError(f"H2 routing-key completeness failed: {h2!r}")
    alignment = (remote_result.get("report") or {}).get("arc_easy", {}).get(
        "paired_item_alignment"
    ) or {}
    if alignment.get("ok") is not True:
        raise RuntimeError(f"paired ARC item alignment failed: {alignment!r}")
    if arc.get("paired_item_alignment_ok") is False:
        raise RuntimeError("ARC paired_item_alignment_ok is False")


def _examples_from_normalized(
    rows: list[dict[str, Any]],
    *,
    kind: str,
) -> list[Any]:
    if kind == "hellaswag":
        return [
            parse_hellaswag_row(row, index=int(row.get("index", i)))
            for i, row in enumerate(rows)
        ]
    if kind == "arc_easy":
        return [
            parse_arc_easy_row(row, index=int(row.get("index", i)))
            for i, row in enumerate(rows)
        ]
    raise ValueError(f"unknown kind: {kind}")


def load_pilot_examples_from_acquisition(
    acquisition: dict[str, Any],
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Load N=100 selected examples from acquired normalized JSONL."""
    hs_meta = acquisition["hellaswag"]
    arc_meta = acquisition["arc_easy"]
    hs_acq = hs_meta["acquisition"]
    arc_acq = arc_meta["acquisition"]
    hs_rows = load_normalized_jsonl(hs_acq["normalized_jsonl"])
    arc_rows = load_normalized_jsonl(arc_acq["normalized_jsonl"])
    hs_sel = select_normalized_rows(hs_rows, list(hs_meta["indices"]))
    arc_sel = select_normalized_rows(arc_rows, list(arc_meta["indices"]))
    if len(hs_sel) != PILOT_N or len(arc_sel) != PILOT_N:
        raise RuntimeError(
            f"selection size mismatch: hs={len(hs_sel)} arc={len(arc_sel)}"
        )
    hs_ex = _examples_from_normalized(hs_sel, kind="hellaswag")
    arc_ex = _examples_from_normalized(arc_sel, kind="arc_easy")
    # Preserve original item IDs through selection.
    for ex, row in zip(hs_ex, hs_sel, strict=True):
        if ex.item_id != row["item_id"]:
            raise RuntimeError("HellaSwag item_id lost during selection")
    for ex, row in zip(arc_ex, arc_sel, strict=True):
        if ex.item_id != row["item_id"]:
            raise RuntimeError("ARC-Easy item_id lost during selection")
    meta = {
        "hellaswag_n": len(hs_ex),
        "arc_easy_n": len(arc_ex),
        "hellaswag_normalized_sha256": hs_acq["normalized_sha256"],
        "arc_easy_normalized_sha256": arc_acq["normalized_sha256"],
        "hellaswag_item_ids": [ex.item_id for ex in hs_ex],
        "arc_easy_item_ids": [ex.item_id for ex in arc_ex],
    }
    return hs_ex, arc_ex, meta


def run_pilot_scoring(
    model: nn.Module,
    *,
    tokenizer: EncodeTokenizer,
    hellaswag_examples: list[Any],
    arc_easy_examples: list[Any],
    device: torch.device | str | None = None,
    max_text_len_hs: int = 256,
    max_text_len_arc: int = 512,
) -> dict[str, Any]:
    """Run actual HellaSwag + paired ARC-Easy evaluators; preserve item IDs."""
    hs = evaluate_hellaswag(
        model,
        hellaswag_examples,
        tokenizer,
        max_text_len=max_text_len_hs,
        device=device,
    )
    arc = evaluate_arc_easy_frozen_delta(
        model,
        arc_easy_examples,
        tokenizer,
        max_text_len=max_text_len_arc,
        device=device,
    )
    alignment = verify_paired_item_alignment(
        list((arc.get("baseline") or {}).get("details") or []),
        list((arc.get("frozen") or {}).get("details") or []),
    )
    report = pilot_report_bundle(hellaswag=hs, arc_easy_delta=arc)
    return {
        "hellaswag": hs,
        "arc_easy": arc,
        "paired_item_alignment": alignment,
        "report": report,
    }


def run_pilot_job_core(
    model: HuginnMinimal,
    *,
    tokenizer: EncodeTokenizer,
    hellaswag_examples: list[Any],
    arc_easy_examples: list[Any],
    device: torch.device | str | None = None,
    probe_tokens: torch.Tensor | None = None,
    require_cuda_l40s: bool = False,
    load_meta: dict[str, Any] | None = None,
    dataset_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Executable pilot body shared by Modal remote and local mocked path."""
    if require_cuda_l40s:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for L40S behavioral pilot")
        device_name = torch.cuda.get_device_name(0)
        if "L40S" not in device_name.upper():
            raise RuntimeError(f"required L40S; found {device_name!r}")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 required on L40S pilot path")
    else:
        device_name = "cpu-fixture"

    model.eval()
    if probe_tokens is None:
        device_t = next(model.parameters()).device
        probe_tokens = torch.randint(0, model.cfg.vocab_size, (1, 8), device=device_t)
    boundary = validate_h1_and_h2_at_boundary4(model, probe_tokens)
    scoring = run_pilot_scoring(
        model,
        tokenizer=tokenizer,
        hellaswag_examples=hellaswag_examples,
        arc_easy_examples=arc_easy_examples,
        device=device,
    )
    hs = scoring["hellaswag"]
    arc = scoring["arc_easy"]
    alignment = scoring["paired_item_alignment"]
    report = scoring["report"]

    hs_details = list(hs.get("details") or [])
    arc_b = list((arc.get("baseline") or {}).get("details") or [])
    hs_ids = [d.get("item_id") for d in hs_details]
    arc_ids = [d.get("item_id") for d in arc_b]
    h1 = boundary.get("h1_cache_boundary") or {}
    h2 = boundary.get("h2_cache_boundary") or {}
    acceptance_checks = {
        "cache_h1_ok": bool(h1.get("ok")),
        "cache_h2_ok": bool(h2.get("ok")),
        "h1_routing_key_completeness_ok": bool(h1.get("routing_key_completeness_ok")),
        "h2_routing_key_completeness_ok": bool(h2.get("routing_key_completeness_ok")),
        "routing_vs_reference_ok": bool(
            (boundary.get("routing_vs_reference") or {}).get("ok")
        ),
        "hellaswag_present": int(hs.get("n") or 0) == len(hellaswag_examples),
        "arc_easy_present": arc.get("delta_pp") is not None
        and int((arc.get("baseline") or {}).get("n") or 0) == len(arc_easy_examples),
        "paired_item_alignment_ok": bool(alignment.get("ok")),
        "item_ids_preserved_hs": all(i is not None for i in hs_ids)
        and len(set(hs_ids)) == len(hs_ids),
        "item_ids_preserved_arc": all(i is not None for i in arc_ids)
        and len(set(arc_ids)) == len(arc_ids),
        "unique_item_ids_hs": len(set(hs_ids))
        == len(hs_ids)
        == len(hellaswag_examples),
        "unique_item_ids_arc": len(set(arc_ids))
        == len(arc_ids)
        == len(arc_easy_examples),
    }
    acceptance_checks["all_passed"] = all(acceptance_checks.values())

    status = (
        "ok" if acceptance_checks["all_passed"] and boundary.get("ok") else "failed"
    )
    return {
        "status": status,
        "device_name": device_name,
        "dtype": str(next(model.parameters()).dtype),
        "tuple_unpacked": True,
        "load_meta": load_meta or {},
        "dataset_meta": dataset_meta or {},
        "cache_boundary_bundle": boundary,
        "cache_boundary": boundary.get("h1_cache_boundary"),
        "h1_cache_boundary": boundary.get("h1_cache_boundary"),
        "h2_cache_boundary": boundary.get("h2_cache_boundary"),
        "routing_vs_reference": boundary.get("routing_vs_reference"),
        "h1_measurement_layers": boundary.get("h1_measurement_layers"),
        "boundary_completed_recurrences": BOUNDARY_COMPLETED_RECURRENCES,
        "benchmark_results": {
            "hellaswag": hs,
            "arc_easy": arc,
        },
        "report": report,
        "paired_item_alignment": alignment,
        "acceptance_checks": acceptance_checks,
        "diagnostic_pilot_only": True,
        "not_full_benchmark_equivalence": True,
        "dataset_scoring_pending_download": False,
        "benchmark_sweeps": False,
        "checkpoint_redownload": False,
        "claims_pretrained_fidelity": False,
    }


def run_local_synthetic_pilot_job(
    *,
    fixture_dir: Path | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Full local path with synthetic fixtures (no Modal, no Hub download)."""
    from routerinterp.fidelity.datasets import write_synthetic_pilot_fixtures
    from routerinterp.runtime.config import tiny_fixture_config
    from routerinterp.runtime.fixtures import build_tiny_huginn

    class _FakeTok:
        def encode(
            self, text: str, *, bos: bool = False, eos: bool = False
        ) -> list[int]:
            ids = [max(1, (ord(c) % 50) + 1) for c in text]
            if bos:
                ids = [0] + ids
            if eos:
                ids = ids + [1]
            return ids or ([0] if bos else [])

    dest = fixture_dir or Path("/tmp/routerinterp_pilot_synth")
    paths = write_synthetic_pilot_fixtures(dest)
    hs_rows = load_normalized_jsonl(paths["hellaswag"])
    arc_rows = load_normalized_jsonl(paths["arc_easy"])
    hs_ex = _examples_from_normalized(hs_rows, kind="hellaswag")
    arc_ex = _examples_from_normalized(arc_rows, kind="arc_easy")
    cfg = tiny_fixture_config(loop_times=8)
    model = build_tiny_huginn(seed=seed, cfg=cfg)
    result = run_pilot_job_core(
        model,
        tokenizer=_FakeTok(),
        hellaswag_examples=hs_ex,
        arc_easy_examples=arc_ex,
        device="cpu",
        require_cuda_l40s=False,
        dataset_meta={
            "synthetic": True,
            "hellaswag_path": str(paths["hellaswag"]),
            "arc_easy_path": str(paths["arc_easy"]),
        },
    )
    return result


def acquire_and_prepare_remote_examples(
    *,
    cache_root: Path | None = None,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Acquire pinned Hub datasets (prepare/remote) and return selected examples."""
    acquisition = acquire_pilot_datasets(cache_root=cache_root, force=False)
    return load_pilot_examples_from_acquisition(acquisition)
