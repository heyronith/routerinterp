"""Calibration-only execution readiness (T005-S2-B-R1; $0 prepare).

Records raw timing samples, peak memory, routing equivalence, and measured
continuation cost ratios. Does not authorize or launch spend.
"""

from __future__ import annotations

from typing import Any

import torch

from routerinterp.fidelity.functional_reference import (
    bundle_from_module_state,
    functional_reference_protocol,
    routing_equivalence_report,
)
from routerinterp.fidelity.throughput import (
    SEQUENCE_LENGTHS,
    measure_throughput_matrix,
    throughput_benchmark_protocol,
)
from routerinterp.models.calib_estimate import (
    CALIBRATION_CEILING_USD,
    CALIBRATION_RUN_ID,
    CALIBRATION_TASK_ID,
    PINNED_EXISTING_IMAGE_ID,
    calibration_cost_plan,
    l40s_calibration_spec,
    proposed_authorization_row,
)
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.moe import topk_sigmoid_route


def build_calibration_record(
    throughput: dict[str, Any],
    routing: dict[str, Any],
    *,
    model_source: str,
) -> dict[str, Any]:
    """Assemble the calibration evidence payload (timing/memory/routing/ratios)."""
    cells = list(throughput.get("cells") or [])
    return {
        "task_id": CALIBRATION_TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "model_source": model_source,
        "sequence_lengths": list(throughput.get("sequence_lengths") or []),
        "modes": list(throughput.get("modes") or []),
        "raw_timing_samples": [
            {
                "sequence_length": c["sequence_length"],
                "mode": c["mode"],
                "wall_seconds_samples": list(c.get("wall_seconds_samples") or []),
                "wall_seconds_mean": c.get("wall_seconds_mean"),
                "wall_seconds_std": c.get("wall_seconds_std"),
            }
            for c in cells
        ],
        "peak_memory": [
            {
                "sequence_length": c["sequence_length"],
                "mode": c["mode"],
                "peak_gpu_memory_bytes": c.get("peak_gpu_memory_bytes"),
            }
            for c in cells
        ],
        "measured_continuation_cost_ratios": throughput.get(
            "measured_continuation_cost_ratios"
        ),
        "routing_equivalence": routing,
        "prefix_h1_h2_separated": True,
        "executed": bool(throughput.get("executed")),
    }


@torch.inference_mode()
def measure_routing_equivalence(
    model: HuginnMinimal,
    *,
    seq_len: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare primary router outputs to the independent functional reference."""
    torch.manual_seed(seed)
    bundle = bundle_from_module_state(model, topk=model.cfg.num_activated_experts)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    reports: list[dict[str, Any]] = []
    from routerinterp.runtime import references as ref

    for i, router in enumerate(bundle.routers[: min(3, len(bundle.routers))]):
        hidden = torch.randn(
            1, seq_len, model.cfg.model_dim, device=device, dtype=dtype
        )
        gamma = bundle.rmsnorm_gammas[i].to(device=device, dtype=dtype)
        x = ref.ref_rmsnorm_affine(hidden, gamma)
        w = router.weight.to(device=device, dtype=dtype)
        primary = topk_sigmoid_route(x, w, n_experts=w.shape[0], topk=router.topk)
        reports.append(
            routing_equivalence_report(x, primary.indices, primary.scores, router)
        )
    return {
        "ok": all(bool(r.get("ok")) for r in reports),
        "n_layers_checked": len(reports),
        "reports": reports,
        "independent_reference": functional_reference_protocol(),
        "bundle_source": bundle.source,
    }


def run_local_calibration_smoke(
    *,
    sequence_lengths: tuple[int, ...] = (32,),
    repeats: int = 1,
    warmup: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """CPU-safe calibration dry-run on a tiny fixture (not pretrained spend)."""
    model = build_tiny_huginn(seed=seed)
    thr = measure_throughput_matrix(
        sequence_lengths=sequence_lengths,
        model=model,
        repeats=repeats,
        warmup=warmup,
        seed=seed,
        device="cpu",
    )
    routing = measure_routing_equivalence(model, seed=seed)
    record = build_calibration_record(
        thr, routing, model_source="tiny_fixture_local_smoke"
    )
    return {
        "ok": bool(routing.get("ok")) and bool(thr.get("executed")),
        "throughput": thr,
        "routing_equivalence": routing,
        "calibration_record": record,
        "paid_execution": False,
    }


def calibration_readiness_report() -> dict[str, Any]:
    """Full readiness report without launching Modal."""
    cost = calibration_cost_plan()
    auth = proposed_authorization_row()
    local = run_local_calibration_smoke()
    return {
        "task": CALIBRATION_TASK_ID,
        "authorization_usd": 0,
        "proposed_authorization": auth,
        "cost_plan": cost,
        "resource_spec": l40s_calibration_spec().__dict__,
        "ceiling_usd": CALIBRATION_CEILING_USD,
        "within_ceiling": cost["within_ceiling"],
        "existing_image_id": PINNED_EXISTING_IMAGE_ID,
        "throughput_protocol": throughput_benchmark_protocol(),
        "functional_reference": functional_reference_protocol(),
        "local_smoke": local,
        "sequence_lengths_full": list(SEQUENCE_LENGTHS),
        "prohibitions": [
            "no_paid_execution_until_activated",
            "no_benchmark_sweeps",
            "no_checkpoint_redownload",
            "no_T006",
        ],
        "ok": bool(cost["within_ceiling"]) and bool(local.get("ok")),
    }
