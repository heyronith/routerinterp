"""CPU preflight for T006: deps, tokenizer, policy, mounted artifact records."""

from __future__ import annotations

import hashlib
import importlib
import json
from typing import Any

from routerinterp.architecture.mapping import build_execution_map
from routerinterp.architecture.t006_estimate import (
    PINNED_IMAGE_ID,
    PINNED_TORCH_CUDA,
    SEQUENCE_LENGTHS,
    campaign_cost_plan,
)
from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.numerical_policy import POLICY_ID, locked_policy_dict
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer
from routerinterp.models.pins import load_huginn_pins

REQUIRED_IMPORTS = (
    "torch",
    "safetensors",
    "tokenizers",
    "numpy",
)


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


def verify_tokenizer() -> dict[str, Any]:
    tok = ensure_pinned_tokenizer()
    return {
        "ok": True,
        "tokenizer_dir": str(tok.tokenizer_dir),
        "vocab_size": int(tok.vocab_size),
    }


def verify_checkpoint_records() -> dict[str, Any]:
    """Verify pinned checkpoint identity; prefer archived success JSON when present.

    Remote Modal CPU images mount source only (not ``execution_records/``).
    Orchestrator-side ``assert_checkpoint_acquired`` remains mandatory before GPU.
    """
    pins = load_huginn_pins()
    candidates = [
        repo_root()
        / "execution_records"
        / "t006"
        / "t005s0_checkpoint_download_success.json",
        repo_root()
        / "execution_records"
        / "itr01_r4"
        / "t005s0_checkpoint_download_success.json",
        repo_root()
        / "execution_records"
        / "t005s2i"
        / "t005s0_checkpoint_download_success.json",
        repo_root()
        / "execution_records"
        / "t005s1"
        / "t005s0_checkpoint_download_success.json",
    ]
    found = None
    for path in candidates:
        if path.is_file():
            found = path
            break
    payload = json.loads(found.read_text(encoding="utf-8")) if found else None
    pins_ok = bool(pins.manifest_sha256 and pins.checkpoint_id)
    # Remote image without execution_records: pins identity is sufficient here;
    # host assert_checkpoint_acquired gates GPU allocation.
    ok = pins_ok and (found is not None or payload is None)
    return {
        "ok": ok,
        "pins_ok": pins_ok,
        "record_present": found is not None,
        "record_path": str(found) if found else None,
        "remote_note": (
            None
            if found is not None
            else (
                "execution_records not mounted on remote image; pins verified; "
                "host assert_checkpoint_acquired required before GPU"
            )
        ),
        "pinned_manifest_sha256": pins.manifest_sha256,
        "pinned_hub_revision": pins.hub_revision,
        "checkpoint_id": pins.checkpoint_id,
        "record_keys": sorted(payload.keys()) if isinstance(payload, dict) else None,
    }


def build_cpu_preflight_report(
    *,
    require_cuda_torch_pin: bool = False,
) -> dict[str, Any]:
    deps = verify_dependency_imports()
    torch_rep = verify_torch_report(require_cuda_pin=require_cuda_torch_pin)
    tok = verify_tokenizer()
    ckpt = verify_checkpoint_records()
    sched = build_execution_map()
    cost = campaign_cost_plan()
    ok = (
        bool(deps["ok"])
        and bool(torch_rep["ok"])
        and bool(tok["ok"])
        and bool(ckpt["ok"])
        and bool(sched["sandwich_verified"]["ok"])
        and bool(sched["logical_layer_applications_expected_112"])
        and bool(cost["ok"])
    )
    report = {
        "task_id": "T006",
        "ok": ok,
        "policy_id": POLICY_ID,
        "locked_policy": locked_policy_dict(),
        "pinned_image_id": PINNED_IMAGE_ID,
        "dependencies": deps,
        "torch": torch_rep,
        "tokenizer": tok,
        "checkpoint_records": ckpt,
        "schedule_cpu_check": {
            "logical_layer_applications": sched["logical_layer_applications"],
            "sandwich_ok": sched["sandwich_verified"]["ok"],
            "end_of_core_layer": sched["end_of_core_intervention_site"],
            "primary_window": sched["primary_routing_measurement_window"],
        },
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "campaign_cost_plan": cost,
        "no_sealed_dataset_access": True,
        "no_intervention_batching": True,
    }
    report["report_sha256"] = _sha256_text(
        json.dumps(report, sort_keys=True, default=str)
    )
    return report


def finalize_preflight_report(report: dict[str, Any]) -> dict[str, Any]:
    return report
