"""CPU-only staged Modal preflight for ITR-01-R4 full Path-C revalidation."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.behavioral_acceptance import (
    arc_easy_delta_acceptance_range_pp,
    hellaswag_acceptance_range_pp,
)
from routerinterp.fidelity.behavioral_r4_estimate import PINNED_TORCH_CUDA, TASK_ID
from routerinterp.fidelity.dataset_hash_verify import (
    archived_acquisition_hashes,
    verify_datasets_against_archive,
)
from routerinterp.fidelity.datasets import (
    ARC_EASY_N_FULL,
    HELLASWAG_N_FULL,
    acquire_arc_easy,
    acquire_hellaswag,
    dataset_cache_root,
    sha256_file,
)
from routerinterp.fidelity.full_sweep_data import stage_full_sweep_datasets
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    SCIENTIFIC_BATCH_SIZE,
    SCIENTIFIC_ROW_INDEX,
    locked_policy_dict,
)
from routerinterp.fidelity.prepare_behavioral_continuation import validate_dependencies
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
        "cuda_available": bool(torch.cuda.is_available()),
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "require_cuda_pin": require_cuda_pin,
        "pin_match": pin_ok if require_cuda_pin else None,
        "note": note,
        "ok": (not require_cuda_pin) or pin_ok,
    }


def verify_full_dataset_hashes() -> dict[str, Any]:
    hs = acquire_hellaswag()
    arc = acquire_arc_easy()
    archive = verify_datasets_against_archive()
    hs_path = Path(hs["normalized_jsonl"])
    arc_path = Path(arc["normalized_jsonl"])
    ok = (
        hs_path.is_file()
        and arc_path.is_file()
        and int(hs["n_rows"]) == HELLASWAG_N_FULL
        and int(arc["n_rows"]) == ARC_EASY_N_FULL
        and bool(archive.get("ok"))
    )
    return {
        "hellaswag": {
            "path": str(hs_path),
            "n_rows": hs["n_rows"],
            "expected_n": HELLASWAG_N_FULL,
            "normalized_sha256": hs["normalized_sha256"],
            "file_sha256": sha256_file(hs_path),
        },
        "arc_easy": {
            "path": str(arc_path),
            "n_rows": arc["n_rows"],
            "expected_n": ARC_EASY_N_FULL,
            "normalized_sha256": arc["normalized_sha256"],
            "file_sha256": sha256_file(arc_path),
        },
        "archive_verification": archive,
        "cache_root": str(dataset_cache_root()),
        "ok": ok,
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


def verify_acceptance_thresholds_locked() -> dict[str, Any]:
    hs_lo, hs_hi, hs_t = hellaswag_acceptance_range_pp()
    arc_lo, arc_hi, arc_t = arc_easy_delta_acceptance_range_pp()
    ok = (
        abs(hs_lo - 54.1) < 1e-9
        and abs(hs_hi - 56.1) < 1e-9
        and abs(arc_lo - (-11.1)) < 1e-9
        and abs(arc_hi - (-8.1)) < 1e-9
    )
    return {
        "hellaswag_acc_pp": {"lo": hs_lo, "hi": hs_hi, "target": hs_t},
        "arc_easy_delta_pp": {"lo": arc_lo, "hi": arc_hi, "target": arc_t},
        "thresholds_relaxed": False,
        "ok": ok,
    }


def verify_staging() -> dict[str, Any]:
    dest = repo_root() / "execution_records" / "itr01_r4" / "full_sweep_data"
    staged = stage_full_sweep_datasets(dest=dest)
    return {"ok": bool(staged.get("ok")), "staging": staged}


def verify_attached_full_sweep_data() -> dict[str, Any]:
    """Validate corpora attached at ``/full_sweep_data`` (Modal staged image)."""
    from routerinterp.fidelity.full_sweep_data import (
        FULL_SWEEP_DATA_REMOTE_DIR,
        load_attached_full_sweep_paths,
    )

    try:
        attached = load_attached_full_sweep_paths(FULL_SWEEP_DATA_REMOTE_DIR)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    man = attached["manifest"]
    hs_n = int(man["hellaswag"]["n_rows"])
    arc_n = int(man["arc_easy"]["n_rows"])
    archived = archived_acquisition_hashes()
    hs_match = (
        man["hellaswag"]["normalized_sha256"]
        == archived["hellaswag_normalized_sha256"]
    )
    arc_match = (
        man["arc_easy"]["normalized_sha256"]
        == archived["arc_easy_normalized_sha256"]
    )
    ok = (
        hs_n == HELLASWAG_N_FULL
        and arc_n == ARC_EASY_N_FULL
        and bool(hs_match)
        and bool(arc_match)
        and Path(attached["hellaswag_jsonl"]).is_file()
        and Path(attached["arc_easy_jsonl"]).is_file()
    )
    return {
        "ok": ok,
        "hellaswag_n": hs_n,
        "arc_easy_n": arc_n,
        "hellaswag_sha256": man["hellaswag"]["normalized_sha256"],
        "arc_easy_sha256": man["arc_easy"]["normalized_sha256"],
        "archive_match": {"hellaswag": hs_match, "arc_easy": arc_match},
        "paths": {
            "hellaswag": str(attached["hellaswag_jsonl"]),
            "arc_easy": str(attached["arc_easy_jsonl"]),
        },
    }


def build_cpu_preflight_report(
    *,
    require_cuda_torch_pin: bool = False,
    stage_datasets: bool = True,
    use_attached_full_sweep: bool = False,
) -> dict[str, Any]:
    deps_local = validate_dependencies()
    deps_imports = verify_dependency_imports()
    torch_report = verify_torch_report(require_cuda_pin=require_cuda_torch_pin)
    if use_attached_full_sweep:
        datasets = verify_attached_full_sweep_data()
        staging = {"ok": True, "mode": "attached_full_sweep"}
    else:
        datasets = verify_full_dataset_hashes()
        staging = verify_staging() if stage_datasets else {"ok": True, "skipped": True}
    tokenizer = verify_tokenizer()
    policy = verify_locked_policy_contract()
    provenance = verify_checkpoint_provenance_pins()
    thresholds = verify_acceptance_thresholds_locked()
    paths = {
        "repo_root": str(repo_root()),
        "dataset_cache_root": str(dataset_cache_root()),
        "repo_root_exists": repo_root().is_dir(),
        "ok": repo_root().is_dir(),
    }
    ok = all(
        bool(x.get("ok"))
        for x in (
            deps_local,
            deps_imports,
            torch_report,
            datasets,
            tokenizer,
            policy,
            provenance,
            thresholds,
            staging,
            paths,
        )
    )
    return {
        "task_id": TASK_ID,
        "schema": "itr01_r4_cpu_preflight_v1",
        "gpu_allocated": False,
        "dependencies_local": deps_local,
        "dependency_imports": deps_imports,
        "torch": torch_report,
        "datasets": datasets,
        "tokenizer": tokenizer,
        "locked_policy": policy,
        "checkpoint_provenance_pins": provenance,
        "acceptance_thresholds": thresholds,
        "staging": staging,
        "resolved_paths": paths,
        "report_sha256": None,
        "ok": ok,
    }


def finalize_preflight_report(report: dict[str, Any]) -> dict[str, Any]:
    body = dict(report)
    body.pop("report_sha256", None)
    digest = _sha256_text(json.dumps(body, sort_keys=True, default=str))
    body["report_sha256"] = digest
    return body
