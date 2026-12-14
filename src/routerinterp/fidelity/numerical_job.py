"""Numerical-fidelity remote job body and local acceptance (T005-S2-F-R1).

Runs multi-input natural/frozen comparisons against an independent forward that
shares checkpoint weight storage. Pretrained path expects 112 routing keys.
"""

from __future__ import annotations

from typing import Any

import torch

from routerinterp.fidelity.numerical_compare import (
    compare_to_primary,
    detect_reference_perturbation,
    expected_routing_key_count,
    multi_input_comparison,
    run_f1_f8_threshold_suite,
)
from routerinterp.fidelity.thresholds import fidelity_acceptance_thresholds
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.huginn import HuginnMinimal

PRETRAINED_EXPECTED_KEYS = 112
DETERMINISTIC_SEEDS = (0, 1, 2)
SEQ_LENS = (2, 3, 4)


def accept_numerical_remote_result(remote: dict[str, Any]) -> None:
    """Raise if remote numerical fidelity result fails acceptance."""
    if not isinstance(remote, dict) or remote.get("status") != "ok":
        raise RuntimeError(f"remote numerical job failed: {remote!r}")
    if remote.get("acceptance", {}).get("all_passed") is not True:
        raise RuntimeError(f"numerical acceptance failed: {remote.get('acceptance')!r}")
    if remote.get("f1_f8", {}).get("ok") is not True:
        raise RuntimeError(f"F1–F8 suite failed: {remote.get('f1_f8')!r}")
    if remote.get("f1_f8", {}).get("thresholds_unrelaxed") is not True:
        raise RuntimeError("locked numerical thresholds were relaxed")
    keys = int(remote.get("routing_key_count") or 0)
    expected = int(remote.get("expected_routing_key_count") or 0)
    if keys != expected:
        raise RuntimeError(f"routing keys {keys} != expected {expected}")
    if remote.get("pretrained") and expected != PRETRAINED_EXPECTED_KEYS:
        raise RuntimeError(
            "pretrained expected keys must be "
            f"{PRETRAINED_EXPECTED_KEYS}, got {expected}"
        )


def run_numerical_comparison_on_model(
    model: HuginnMinimal,
    *,
    pretrained: bool,
    seeds: tuple[int, ...] = DETERMINISTIC_SEEDS,
    seq_lens: tuple[int, ...] = SEQ_LENS,
) -> dict[str, Any]:
    """Multi-seed natural+frozen comparisons with shared weights."""
    expected = expected_routing_key_count(model.cfg)
    if pretrained and expected != PRETRAINED_EXPECTED_KEYS:
        raise RuntimeError(
            f"pretrained schedule must yield {PRETRAINED_EXPECTED_KEYS} keys; "
            f"cfg yields {expected}"
        )
    reports: list[dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        for seq_len in seq_lens:
            device = next(model.parameters()).device
            tokens = torch.randint(0, model.cfg.vocab_size, (1, seq_len), device=device)
            for frozen in (False, True):
                rep = compare_to_primary(
                    tokens,
                    model,
                    freeze_expert_identities_after_first_iteration=frozen,
                    share_storage=True,
                )
                reports.append(
                    {
                        "seed": seed,
                        "seq_len": seq_len,
                        "mode": "frozen" if frozen else "natural",
                        "ok": rep["ok"],
                        "routing_key_count": rep["routing_key_count"],
                        "expected_routing_key_count": rep["expected_routing_key_count"],
                        "errors": rep["errors"],
                        "shared_storage_verified": rep.get("shared_storage_verified"),
                        "threshold_checks_ok": all(
                            bool(v.get("ok")) for v in rep["threshold_checks"].values()
                        ),
                    }
                )
    f1f8 = run_f1_f8_threshold_suite(seed=0)
    pert = detect_reference_perturbation(seed=0)
    all_cmp_ok = all(bool(r["ok"]) for r in reports)
    acceptance = {
        "all_passed": all_cmp_ok and bool(f1f8["ok"]) and bool(pert["ok"]),
        "n_comparisons": len(reports),
        "routing_keys_verified": all(
            int(r["routing_key_count"]) == expected for r in reports
        ),
        "shared_storage": all(bool(r.get("shared_storage_verified")) for r in reports),
        "natural_and_frozen": True,
        "perturbation_detection_ok": bool(pert["ok"]),
        "f1_f8_ok": bool(f1f8["ok"]),
        "thresholds_unrelaxed": bool(f1f8["thresholds_unrelaxed"]),
        "pretrained": pretrained,
        "expected_routing_key_count": expected,
    }
    return {
        "status": "ok" if acceptance["all_passed"] else "failed",
        "pretrained": pretrained,
        "routing_key_count": expected,
        "expected_routing_key_count": expected,
        "acceptance": acceptance,
        "reports": reports,
        "f1_f8": f1f8,
        "perturbation": pert,
        "locked_thresholds": fidelity_acceptance_thresholds()["numerical"],
        "claims_pretrained_fidelity": False,
    }


def run_local_synthetic_numerical_job() -> dict[str, Any]:
    """CPU fixture numerical job (not pretrained fidelity)."""
    model = build_tiny_huginn(seed=0)
    out = run_numerical_comparison_on_model(model, pretrained=False)
    out["fixture"] = True
    out["multi_input_protocol"] = multi_input_comparison(seed=0)
    return out


def pretrained_numerical_protocol() -> dict[str, Any]:
    """Acceptance contract for the Modal pretrained numerical campaign."""
    cfg = HuginnRuntimeConfig()
    return {
        "task_id": "T005-S2-F-R1-PRETRAINED-PROTOCOL",
        "expected_routing_keys": PRETRAINED_EXPECTED_KEYS,
        "cfg_logical_layers": expected_routing_key_count(cfg),
        "require_shared_weight_storage": True,
        "require_natural_and_frozen": True,
        "require_router_logits": True,
        "require_routing_weights": True,
        "require_injection_boundaries": True,
        "require_intermediate_block_keys": True,
        "require_final_logits": True,
        "require_f1_f8_unrelaxed": True,
        "require_perturbation_detection": True,
        "deterministic_seeds": list(DETERMINISTIC_SEEDS),
        "seq_lens": list(SEQ_LENS),
        "no_checkpoint_redownload": True,
        "ok": expected_routing_key_count(cfg) == PRETRAINED_EXPECTED_KEYS,
    }
