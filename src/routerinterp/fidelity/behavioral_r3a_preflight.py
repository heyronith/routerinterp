"""CPU-only staged Modal environment preflight (ITR-01-R3-A).

Verifies dataset and archived-prediction hashes, tokenizer, dependency imports,
and resolved paths on the exact staged image/mounts. No GPU allocation.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.behavioral_carryover import (
    load_archived_predictions_index,
    select_behavioral_subset,
)
from routerinterp.fidelity.behavioral_r3a_estimate import PINNED_TORCH_CUDA
from routerinterp.fidelity.datasets import (
    ARC_EASY_HF_REVISION,
    HELLASWAG_HF_REVISION,
    acquire_arc_easy,
    acquire_hellaswag,
    dataset_cache_root,
    sha256_file,
)
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    SCIENTIFIC_BATCH_SIZE,
    SCIENTIFIC_ROW_INDEX,
    locked_policy_dict,
)
from routerinterp.fidelity.prepare_behavioral_continuation import (
    validate_archived_prediction_coverage,
    validate_dependencies,
)
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer
from routerinterp.models.pins import load_huginn_pins

REQUIRED_IMPORTS = ("torch", "pyarrow", "safetensors", "tokenizers")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_dependency_imports() -> dict[str, Any]:
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name in REQUIRED_IMPORTS:
        try:
            mod = importlib.import_module(name)
            results[name] = {
                "ok": True,
                "version": getattr(mod, "__version__", None),
            }
        except Exception as exc:  # noqa: BLE001
            results[name] = {"ok": False}
            errors[name] = f"{type(exc).__name__}: {exc}"
    return {
        "required": list(REQUIRED_IMPORTS),
        "results": results,
        "errors": errors,
        "ok": not errors,
    }


def verify_torch_report(*, require_cuda_pin: bool = False) -> dict[str, Any]:
    import torch

    version = str(torch.__version__)
    cuda = bool(torch.cuda.is_available())
    pin_ok = True
    note = None
    if require_cuda_pin:
        pin_ok = version.startswith(PINNED_TORCH_CUDA.split("+")[0]) and (
            "+cu124" in version or version == PINNED_TORCH_CUDA
        )
        if not pin_ok:
            note = (
                f"torch {version!r} does not match pinned {PINNED_TORCH_CUDA!r}"
            )
    return {
        "torch_version": version,
        "cuda_available": cuda,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "require_cuda_pin": require_cuda_pin,
        "pin_match": pin_ok if require_cuda_pin else None,
        "note": note,
        "ok": (not require_cuda_pin) or pin_ok,
    }


def verify_dataset_hashes() -> dict[str, Any]:
    hs = acquire_hellaswag()
    arc = acquire_arc_easy()
    hs_path = Path(hs["normalized_jsonl"])
    arc_path = Path(arc["normalized_jsonl"])
    hs_file = sha256_file(hs_path)
    arc_file = sha256_file(arc_path)
    return {
        "hellaswag": {
            "path": str(hs_path),
            "exists": hs_path.is_file(),
            "normalized_sha256": hs["normalized_sha256"],
            "file_sha256": hs_file,
            "file_matches_recorded": hs_file == hs["normalized_sha256"]
            or hs_file == hs.get("file_sha256"),
            "n_rows": hs["n_rows"],
            "revision": HELLASWAG_HF_REVISION,
        },
        "arc_easy": {
            "path": str(arc_path),
            "exists": arc_path.is_file(),
            "normalized_sha256": arc["normalized_sha256"],
            "file_sha256": arc_file,
            "file_matches_recorded": arc_file == arc["normalized_sha256"]
            or arc_file == arc.get("file_sha256"),
            "n_rows": arc["n_rows"],
            "revision": ARC_EASY_HF_REVISION,
        },
        "cache_root": str(dataset_cache_root()),
        "ok": hs_path.is_file()
        and arc_path.is_file()
        and bool(hs.get("normalized_sha256"))
        and bool(arc.get("normalized_sha256")),
    }


def verify_archived_prediction_hashes() -> dict[str, Any]:
    archived = load_archived_predictions_index()
    hs_path = Path(archived["hellaswag_results"])
    arc_path = Path(archived["arc_easy_paired_results"])
    hs_sha = sha256_file(hs_path) if hs_path.is_file() else None
    arc_sha = sha256_file(arc_path) if arc_path.is_file() else None
    expected_hs = archived.get("hellaswag_sha256")
    expected_arc = archived.get("arc_easy_sha256")
    return {
        "root": archived.get("root"),
        "hellaswag_results": str(hs_path),
        "arc_easy_paired_results": str(arc_path),
        "hellaswag_file_sha256": hs_sha,
        "arc_easy_file_sha256": arc_sha,
        "hellaswag_expected_sha256": expected_hs,
        "arc_easy_expected_sha256": expected_arc,
        "hellaswag_match": hs_sha == expected_hs if hs_sha and expected_hs else False,
        "arc_easy_match": (
            arc_sha == expected_arc if arc_sha and expected_arc else False
        ),
        "exists": bool(archived.get("exists")),
        "ok": bool(archived.get("exists"))
        and hs_sha == expected_hs
        and arc_sha == expected_arc,
    }


def verify_tokenizer() -> dict[str, Any]:
    try:
        tok = ensure_pinned_tokenizer()
        return {
            "ok": tok.vocab_size > 1000,
            "vocab_size": int(tok.vocab_size),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "vocab_size": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def verify_resolved_paths() -> dict[str, Any]:
    root = repo_root()
    cache = dataset_cache_root()
    archive = load_archived_predictions_index()
    return {
        "repo_root": str(root),
        "dataset_cache_root": str(cache),
        "archived_predictions_root": archive.get("root"),
        "repo_root_exists": root.is_dir(),
        "ok": root.is_dir() and cache.is_dir() and bool(archive.get("exists")),
    }


def verify_locked_policy_contract() -> dict[str, Any]:
    policy = locked_policy_dict()
    ok = (
        policy["path_id"] == "C"
        and policy["scientific_batch_size"] == SCIENTIFIC_BATCH_SIZE == 1
        and policy["scientific_row_index"] == SCIENTIFIC_ROW_INDEX == 0
        and policy["rmsnorm_affine_gain_mode"] == "kernel_param_dtype"
        and policy["attention_backend"] == "sdpa_flash"
        and policy["dtype_name"] == "bfloat16"
    )
    return {"policy_id": POLICY_ID, "policy": policy, "ok": ok}


def verify_checkpoint_provenance_pins() -> dict[str, Any]:
    pins = load_huginn_pins()
    return {
        "hub_id": pins.hub_id,
        "hub_revision": pins.hub_revision,
        "checkpoint_id": pins.checkpoint_id,
        "manifest_sha256": pins.manifest_sha256,
        "code_commit": pins.code_commit,
        "ok": bool(pins.manifest_sha256) and len(pins.manifest_sha256) == 64,
    }


def build_cpu_preflight_report(
    *,
    require_cuda_torch_pin: bool = False,
) -> dict[str, Any]:
    """Full CPU-side staged-environment report (local or remote)."""
    deps_local = validate_dependencies()
    deps_imports = verify_dependency_imports()
    torch_report = verify_torch_report(require_cuda_pin=require_cuda_torch_pin)
    datasets = verify_dataset_hashes()
    archived = verify_archived_prediction_hashes()
    coverage = validate_archived_prediction_coverage(select_behavioral_subset())
    tokenizer = verify_tokenizer()
    paths = verify_resolved_paths()
    policy = verify_locked_policy_contract()
    provenance = verify_checkpoint_provenance_pins()
    subset = select_behavioral_subset()
    ok = (
        bool(deps_local.get("ok"))
        and bool(deps_imports.get("ok"))
        and bool(torch_report.get("ok"))
        and bool(datasets.get("ok"))
        and bool(archived.get("ok"))
        and bool(coverage.get("ok"))
        and bool(tokenizer.get("ok"))
        and bool(paths.get("ok"))
        and bool(policy.get("ok"))
        and bool(provenance.get("ok"))
    )
    return {
        "task_id": "ITR-01-R3-A",
        "schema": "itr01_r3a_cpu_preflight_v1",
        "gpu_allocated": False,
        "dependencies_local": deps_local,
        "dependency_imports": deps_imports,
        "torch": torch_report,
        "datasets": datasets,
        "archived_predictions": archived,
        "archived_coverage": coverage,
        "tokenizer": tokenizer,
        "resolved_paths": paths,
        "locked_policy": policy,
        "checkpoint_provenance_pins": provenance,
        "subset": {
            "n_hellaswag": subset["n_hellaswag"],
            "n_arc_easy": subset["n_arc_easy"],
            "selection_sha256": subset["selection_sha256"],
            "seed": subset["seed"],
        },
        "report_sha256": None,
        "ok": ok,
    }


def finalize_preflight_report(report: dict[str, Any]) -> dict[str, Any]:
    body = dict(report)
    body.pop("report_sha256", None)
    digest = _sha256_text(json.dumps(body, sort_keys=True, default=str))
    body["report_sha256"] = digest
    return body
