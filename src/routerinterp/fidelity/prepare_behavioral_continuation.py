"""Behavioral-only continuation readiness (ITR-01-R2-A; $0, no GPU launch).

Uses locally acquired, hash-verified benchmark inputs. Validates dependencies
(including pyarrow) and archived-prediction coverage with no self-substitution.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.behavioral_carryover import (
    AGREEMENT_MIN,
    load_archived_predictions_index,
    select_behavioral_subset,
)
from routerinterp.fidelity.behavioral_scoring import (
    _load_archived_pred_map,
    load_archived_frozen_pred_map,
)
from routerinterp.fidelity.datasets import acquire_arc_easy, acquire_hellaswag
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer

EVIDENCE_DIR = Path("execution_records/itr01_r2_a")
REQUIRED_DEPS = (
    "torch",
    "pyarrow",
)
OPTIONAL_DEPS = (
    "transformers",  # may be unused when pinned tokenizer is pre-staged
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_dependencies() -> dict[str, Any]:
    results: dict[str, bool] = {}
    errors: dict[str, str] = {}
    optional: dict[str, bool] = {}
    for name in REQUIRED_DEPS:
        spec = importlib.util.find_spec(name)
        results[name] = spec is not None
        if spec is None:
            errors[name] = "not_importable"
    for name in OPTIONAL_DEPS:
        optional[name] = importlib.util.find_spec(name) is not None
    torch_version = None
    if results.get("torch"):
        import torch

        torch_version = str(torch.__version__)
    return {
        "required": list(REQUIRED_DEPS),
        "optional": optional,
        "results": results,
        "errors": errors,
        "torch_version": torch_version,
        "pyarrow_required_reason": (
            "Hub parquet shard reads in acquire_hellaswag / acquire_arc_easy; "
            "also required on Modal image for any remote re-acquire. Prefer "
            "staging hash-verified local normalized JSONL to avoid Hub reads."
        ),
        "ok": all(results.values()),
    }


def validate_local_datasets() -> dict[str, Any]:
    hs = acquire_hellaswag()
    arc = acquire_arc_easy()
    hs_path = Path(hs["normalized_jsonl"])
    arc_path = Path(arc["normalized_jsonl"])
    hs_file_sha = _sha256_file(hs_path)
    arc_file_sha = _sha256_file(arc_path)
    return {
        "hellaswag": {
            "normalized_jsonl": str(hs_path),
            "n_rows": hs["n_rows"],
            "normalized_sha256": hs["normalized_sha256"],
            "file_sha256": hs_file_sha,
            "exists": hs_path.is_file(),
        },
        "arc_easy": {
            "normalized_jsonl": str(arc_path),
            "n_rows": arc["n_rows"],
            "normalized_sha256": arc["normalized_sha256"],
            "file_sha256": arc_file_sha,
            "exists": arc_path.is_file(),
        },
        "acquisition_remote_forbidden_at_launch": (
            "Prefer attaching these hash-verified local JSONL files; "
            "do not re-download Hub parquet without pyarrow."
        ),
        "ok": hs_path.is_file() and arc_path.is_file(),
    }


def validate_archived_prediction_coverage(
    subset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    subset = subset or select_behavioral_subset()
    archived = load_archived_predictions_index()
    hs_map = _load_archived_pred_map(Path(archived["hellaswag_results"]))
    arc_map = _load_archived_pred_map(Path(archived["arc_easy_paired_results"]))
    froz_map = load_archived_frozen_pred_map(
        Path(archived["arc_easy_paired_results"])
    )
    hs_miss = [i for i in subset["hellaswag_indices"] if str(i) not in hs_map]
    arc_miss = [i for i in subset["arc_easy_indices"] if str(i) not in arc_map]
    froz_miss = [i for i in subset["arc_easy_indices"] if str(i) not in froz_map]
    return {
        "archived_index_exists": bool(archived.get("exists")),
        "hellaswag_archived_sha256": archived.get("hellaswag_sha256"),
        "arc_easy_archived_sha256": archived.get("arc_easy_sha256"),
        "subset_selection_sha256": subset.get("selection_sha256"),
        "n_hellaswag_subset": len(subset["hellaswag_indices"]),
        "n_arc_subset": len(subset["arc_easy_indices"]),
        "hellaswag_missing_indices": hs_miss[:20],
        "arc_baseline_missing_indices": arc_miss[:20],
        "arc_frozen_missing_indices": froz_miss[:20],
        "n_hellaswag_missing": len(hs_miss),
        "n_arc_baseline_missing": len(arc_miss),
        "n_arc_frozen_missing": len(froz_miss),
        "self_substitution_forbidden": True,
        "ok": (
            bool(archived.get("exists"))
            and not hs_miss
            and not arc_miss
            and not froz_miss
        ),
    }


def build_behavioral_continuation_prepare_report() -> dict[str, Any]:
    deps = validate_dependencies()
    datasets = validate_local_datasets()
    subset = select_behavioral_subset()
    coverage = validate_archived_prediction_coverage(subset)
    tokenizer_ok = False
    tokenizer_error = None
    try:
        tok = ensure_pinned_tokenizer()
        tokenizer_ok = tok.vocab_size > 1000
    except Exception as exc:  # noqa: BLE001
        tokenizer_error = f"{type(exc).__name__}: {exc}"

    return {
        "task_id": "ITR-01-R2-A-behavioral-continuation",
        "paid_execution": False,
        "gpu_execution": False,
        "launch_authorized": False,
        "scope": "behavioral_only_500_item_carryover",
        "agreement_min": AGREEMENT_MIN,
        "self_substitution_forbidden": True,
        "dependencies": deps,
        "local_datasets": datasets,
        "subset": {
            "n_hellaswag": subset["n_hellaswag"],
            "n_arc_easy": subset["n_arc_easy"],
            "selection_sha256": subset["selection_sha256"],
            "seed": subset["seed"],
        },
        "archived_prediction_coverage": coverage,
        "tokenizer": {
            "ok": tokenizer_ok,
            "error": tokenizer_error,
        },
        "modal_image_requirements": {
            "pyarrow_required": True,
            "attach_or_stage_normalized_jsonl": True,
            "attach_t005s2j_archived_predictions": True,
            "prior_failure": (
                "ITR-01-R2 differential remote failed in behavioral_runner "
                "because pyarrow was missing on the pinned runtime image."
            ),
        },
        "no_automatic_retries": True,
        "ok": (
            bool(deps.get("ok"))
            and bool(datasets.get("ok"))
            and bool(coverage.get("ok"))
            and tokenizer_ok
        ),
    }


def write_behavioral_continuation_artifacts(
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    root = root or repo_root()
    out = root / EVIDENCE_DIR
    out.mkdir(parents=True, exist_ok=True)
    report = build_behavioral_continuation_prepare_report()
    path = out / "behavioral_continuation_prepare.json"
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return report
