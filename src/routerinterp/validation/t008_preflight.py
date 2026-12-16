"""Production preflight for T008 instrumentation validation."""

from __future__ import annotations

import hashlib
import importlib
import json
from typing import Any

from routerinterp.architecture.mapping import build_execution_map
from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.numerical_policy import (
    PINNED_GPU,
    PINNED_TORCH_CUDA,
    POLICY_ID,
    locked_policy_dict,
)
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer
from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
    T008_ACCEPTANCE_CRITERIA,
    engineering_positive_control_spec,
)
from routerinterp.models.pins import load_huginn_pins
from routerinterp.validation.t008_estimate import (
    PINNED_IMAGE_ID,
    SEQUENCE_LENGTHS,
    campaign_cost_plan,
)
from routerinterp.validation.t008_preregistration import statistical_preregistration

REQUIRED_IMPORTS = (
    "torch",
    "safetensors",
    "tokenizers",
    "numpy",
)

# Exact pinned identities from configs/model.toml (fail if drift).
EXPECTED_HUB_REVISION = "f1321d5272a11348d5093ad7ab1d310eb9de2e11"
EXPECTED_CHECKPOINT_ID = "checkpoint_0119210"
EXPECTED_MANIFEST_SHA256 = (
    "9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421"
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


def verify_torch_report(*, require_exact_cuda_pin: bool = False) -> dict[str, Any]:
    import torch

    version = str(torch.__version__)
    cuda = bool(torch.cuda.is_available())
    pin_ok = True
    note = None
    if require_exact_cuda_pin:
        pin_ok = version == PINNED_TORCH_CUDA
        if not pin_ok:
            note = (
                f"torch {version!r} does not exactly match pinned "
                f"{PINNED_TORCH_CUDA!r}"
            )
    return {
        "torch_version": version,
        "cuda_available": cuda,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "require_exact_cuda_pin": require_exact_cuda_pin,
        "exact_pin_match": pin_ok if require_exact_cuda_pin else None,
        "note": note,
        "ok": (not require_exact_cuda_pin) or pin_ok,
    }


def verify_tokenizer() -> dict[str, Any]:
    tok = ensure_pinned_tokenizer()
    return {
        "ok": True,
        "tokenizer_dir": str(tok.tokenizer_dir),
        "vocab_size": int(tok.vocab_size),
    }


def verify_exact_checkpoint_pins() -> dict[str, Any]:
    """Require exact pinned revision / checkpoint ID / manifest SHA-256."""
    pins = load_huginn_pins()
    checks = {
        "hub_revision": pins.hub_revision == EXPECTED_HUB_REVISION,
        "checkpoint_id": pins.checkpoint_id == EXPECTED_CHECKPOINT_ID,
        "manifest_sha256": pins.manifest_sha256 == EXPECTED_MANIFEST_SHA256,
    }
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
        / "t005s1"
        / "t005s0_checkpoint_download_success.json",
    ]
    found = next((p for p in candidates if p.is_file()), None)
    payload = json.loads(found.read_text(encoding="utf-8")) if found else None
    ok = all(checks.values())
    return {
        "ok": ok,
        "checks": checks,
        "pinned": {
            "hub_revision": pins.hub_revision,
            "checkpoint_id": pins.checkpoint_id,
            "manifest_sha256": pins.manifest_sha256,
            "hub_id": pins.hub_id,
        },
        "expected": {
            "hub_revision": EXPECTED_HUB_REVISION,
            "checkpoint_id": EXPECTED_CHECKPOINT_ID,
            "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        },
        "record_present": found is not None,
        "record_path": str(found) if found else None,
        "remote_note": (
            None
            if found is not None
            else (
                "execution_records may be absent on remote image; pins verified; "
                "host assert_checkpoint_acquired required before GPU"
            )
        ),
        "record_keys": sorted(payload.keys()) if isinstance(payload, dict) else None,
    }


def verify_production_gates_declared() -> dict[str, Any]:
    """Declare production gates that GPU host must enforce live."""
    return {
        "exact_torch": PINNED_TORCH_CUDA,
        "gpu": PINNED_GPU,
        "dtype": "bfloat16",
        "attention": "SDPBackend.FLASH_ATTENTION_only_fail_closed",
        "path_id": "C",
        "cfg_metadata_must_match_live_modules_after_path_c_switch": True,
        "cpu_fixture_allowance": False,
        "complete_finite_measurement_records_required": True,
        "zero_bias_negative_control_mandatory": True,
        "zero_bias_bypass_forbidden": True,
        "intervention_batching": False,
        "ok": True,
    }


def verify_positive_control_recipe() -> dict[str, Any]:
    spec = engineering_positive_control_spec()
    params = spec["parameters"]
    ok = (
        spec["control_id"] == ENGINEERING_POSITIVE_CONTROL_ID
        and int(params["target_expert_id"]) == 0
        and float(params["logit_bias"]) == 5.0
        and bool(T008_ACCEPTANCE_CRITERIA["zero_bias_negative_control_required"])
    )
    return {
        "ok": ok,
        "control_id": spec["control_id"],
        "target_expert_id": params["target_expert_id"],
        "logit_bias": params["logit_bias"],
        "acceptance_criteria": dict(T008_ACCEPTANCE_CRITERIA),
    }


def build_cpu_preflight_report(
    *,
    require_exact_cuda_torch_pin: bool = False,
) -> dict[str, Any]:
    deps = verify_dependency_imports()
    torch_rep = verify_torch_report(
        require_exact_cuda_pin=require_exact_cuda_torch_pin
    )
    tok = verify_tokenizer()
    ckpt = verify_exact_checkpoint_pins()
    gates = verify_production_gates_declared()
    pos = verify_positive_control_recipe()
    sched = build_execution_map()
    cost = campaign_cost_plan()
    prereg = statistical_preregistration()
    ok = (
        bool(deps["ok"])
        and bool(torch_rep["ok"])
        and bool(tok["ok"])
        and bool(ckpt["ok"])
        and bool(gates["ok"])
        and bool(pos["ok"])
        and bool(sched["sandwich_verified"]["ok"])
        and bool(cost["ok"])
        and bool(prereg["ok"])
        and prereg["retired_per_site_2x_criterion_reinstated"] is False
        and prereg["universal_6pct_detection_floor_imposed"] is False
    )
    report = {
        "task_id": "T008",
        "prepare_task_id": "T008-A",
        "ok": ok,
        "policy_id": POLICY_ID,
        "locked_policy": locked_policy_dict(),
        "pinned_image_id": PINNED_IMAGE_ID,
        "dependencies": deps,
        "torch": torch_rep,
        "tokenizer": tok,
        "checkpoint_pins": ckpt,
        "production_gates": gates,
        "positive_control_recipe": pos,
        "schedule_cpu_check": {
            "logical_layer_applications": sched["logical_layer_applications"],
            "sandwich_ok": sched["sandwich_verified"]["ok"],
            "end_of_core_layer": sched["end_of_core_intervention_site"],
            "primary_window": sched["primary_routing_measurement_window"],
        },
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "campaign_cost_plan": cost,
        "statistical_preregistration_id": prereg["prereg_id"],
        "no_sealed_dataset_access": True,
        "no_affect_direction_estimation": True,
        "no_H1_H3_hypothesis_tests": True,
        "no_T009": True,
        "no_intervention_batching": True,
        "cpu_fixture_allowance_in_pretrained": False,
        "paid_launch_authorized": False,
    }
    report["report_sha256"] = _sha256_text(
        json.dumps(report, sort_keys=True, default=str)
    )
    return report


def finalize_preflight_report(report: dict[str, Any]) -> dict[str, Any]:
    return report
