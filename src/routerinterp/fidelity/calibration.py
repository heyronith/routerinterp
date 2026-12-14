"""Calibration execution helpers (T005-S2-B-R2; $0 prepare).

Records raw timing samples, peak memory, routing equivalence, and measured
continuation cost ratios. Does not authorize or launch spend.
"""

from __future__ import annotations

from typing import Any

import torch

from routerinterp.fidelity.functional_reference import (
    align_router_weights,
    bundle_from_module_state,
    functional_reference_protocol,
    numerical_reference_limitations,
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
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the calibration evidence payload (timing/memory/routing/ratios)."""
    cells = list(throughput.get("cells") or [])
    return {
        "task_id": CALIBRATION_TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "model_source": model_source,
        "load_meta": load_meta,
        "sequence_lengths": list(throughput.get("sequence_lengths") or []),
        "modes": list(throughput.get("modes") or []),
        "raw_timing_samples": [
            {
                "sequence_length": c["sequence_length"],
                "mode": c["mode"],
                "wall_seconds_samples": list(c.get("wall_seconds_samples") or []),
                "wall_seconds_mean": c.get("wall_seconds_mean"),
                "wall_seconds_std": c.get("wall_seconds_std"),
                "completed_recurrences": c.get("completed_recurrences"),
                "prefix_kind": c.get("prefix_kind"),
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
        "h1_prefix_completed_recurrences": throughput.get(
            "h1_prefix_completed_recurrences"
        ),
        "h2_prefix_completed_recurrences": throughput.get(
            "h2_prefix_completed_recurrences"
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
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    bundle = bundle_from_module_state(
        model,
        topk=model.cfg.num_activated_experts,
        device=device,
        dtype=dtype,
    )
    reports: list[dict[str, Any]] = []
    from routerinterp.runtime import references as ref

    for i, router in enumerate(bundle.routers[: min(3, len(bundle.routers))]):
        hidden = torch.randn(
            1, seq_len, model.cfg.model_dim, device=device, dtype=dtype
        )
        gamma = bundle.rmsnorm_gammas[i].to(device=device, dtype=dtype)
        x = ref.ref_rmsnorm_affine(hidden, gamma)
        aligned = align_router_weights(router, device=device, dtype=dtype)
        primary = topk_sigmoid_route(
            x, aligned.weight, n_experts=aligned.weight.shape[0], topk=aligned.topk
        )
        reports.append(
            routing_equivalence_report(x, primary.indices, primary.scores, aligned)
        )
    return {
        "ok": all(bool(r.get("ok")) for r in reports),
        "n_layers_checked": len(reports),
        "reports": reports,
        "independent_reference": functional_reference_protocol(),
        "limitations": numerical_reference_limitations(),
        "claims_pretrained_fidelity": False,
        "bundle_source": bundle.source,
        "device": str(device),
        "dtype": str(dtype),
    }


def run_calibration_body(
    model: HuginnMinimal,
    *,
    model_source: str,
    load_meta: dict[str, Any] | None = None,
    sequence_lengths: tuple[int, ...] = SEQUENCE_LENGTHS,
    repeats: int = 3,
    warmup: int = 1,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Executable calibration body shared by Modal job and local integration tests.

    Expects an already-loaded ``HuginnMinimal`` (tuple unpacking happens at the
    loader call site). Does not download checkpoints.
    """
    if device is None:
        device = next(model.parameters()).device
    thr = measure_throughput_matrix(
        sequence_lengths=sequence_lengths,
        model=model,
        repeats=repeats,
        warmup=warmup,
        seed=seed,
        device=device,
    )
    routing = measure_routing_equivalence(model, seed=seed)
    record = build_calibration_record(
        thr,
        routing,
        model_source=model_source,
        load_meta=load_meta,
    )
    return {
        "status": "ok",
        "throughput": thr,
        "routing_equivalence": routing,
        "calibration_record": record,
        "load_meta": load_meta,
        "benchmark_sweeps": False,
        "checkpoint_redownload": False,
        "numerical_reference_limitations": numerical_reference_limitations(),
        "claims_pretrained_fidelity": False,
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
    body = run_calibration_body(
        model,
        model_source="tiny_fixture_local_smoke",
        load_meta={"construction": "tiny_fixture", "tuple_unpacked": False},
        sequence_lengths=sequence_lengths,
        repeats=repeats,
        warmup=warmup,
        seed=seed,
        device="cpu",
    )
    return {
        "ok": bool(body["routing_equivalence"].get("ok"))
        and bool(body["throughput"].get("executed")),
        **body,
        "paid_execution": False,
    }


def calibration_readiness_report() -> dict[str, Any]:
    """Full readiness report without launching Modal."""
    cost = calibration_cost_plan()
    auth = proposed_authorization_row()
    local = run_local_calibration_smoke()
    return {
        "task": "T005-S2-B-R2",
        "authorization_usd": 0,
        "proposed_authorization": auth,
        "cost_plan": cost,
        "resource_spec": l40s_calibration_spec().__dict__,
        "ceiling_usd": CALIBRATION_CEILING_USD,
        "within_ceiling": cost["within_ceiling"],
        "existing_image_id": PINNED_EXISTING_IMAGE_ID,
        "throughput_protocol": throughput_benchmark_protocol(),
        "functional_reference": functional_reference_protocol(),
        "numerical_reference_limitations": numerical_reference_limitations(),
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
