"""Independent source-derived pretrained reference path (T005-S2-B).

Covers intermediate activations, routing traces, and logits. Runtime
self-consistency is **not** independent validation. Upstream IFM golden
tensor dumps remain inaccessible; formula-level and fixture-level references
are the executable independent path until IFM artifacts are obtained.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.runtime import references as ref
from routerinterp.runtime.differential import (
    FIDELITY_LIMITATIONS,
    UNSUPPORTED_WITHOUT_XLLM_EXTENSION,
    differential_report,
    try_import_xllm,
)
from routerinterp.runtime.fixtures import build_tiny_huginn
from routerinterp.runtime.moe import topk_sigmoid_route

XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
REFERENCE_MODULE = "routerinterp.runtime.references"
DIFFERENTIAL_MODULE = "routerinterp.runtime.differential"

INACCESSIBLE_UPSTREAM = (
    {
        "component": "IFM Hub golden logit / activation dumps",
        "status": "inaccessible",
        "evidence": (
            "Pinned Hub artifact ships weights+tokenizer+config+manifest; "
            "no published golden tensor dumps located "
            "(docs/MINIMAL_PYTORCH_RUNTIME.md §4.1)"
        ),
    },
    {
        "component": "xLLM Part I eval tensor sidecars",
        "status": "inaccessible",
        "evidence": (
            "eval_native.py / HellaSwag task reproduce metrics, not activation dumps"
        ),
    },
    {
        "component": "Paper Appendix C probe tensor files",
        "status": "inaccessible",
        "evidence": "Appendix C describes protocol only; no tensor files shipped",
    },
    {
        "component": "Stock xLLM GroupRMSNorm / mgmm without xllm_extension",
        "status": "inaccessible_on_cpu_ci",
        "evidence": (
            "Requires CUDA xllm_extension; listed in UNSUPPORTED_WITHOUT_XLLM_EXTENSION"
        ),
    },
)


def _routing_vs_reference(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    x = torch.randn(2, 6, 16)
    w = torch.randn(4, 16)
    trace = topk_sigmoid_route(x, w, n_experts=4, topk=2)
    scores, indices, logits = ref.ref_topk_sigmoid_route(x, w, topk=2)
    idx_ok = bool(torch.equal(trace.indices, indices))
    score_err = float((trace.scores.float() - scores.float()).abs().max().item())
    logit_err = float((trace.router_logits - logits).abs().max().item())
    return {
        "indices_exact": idx_ok,
        "scores_max_abs_err": score_err,
        "logits_max_abs_err": logit_err,
        "ok": idx_ok and score_err < 1e-6 and logit_err < 1e-6,
    }


@torch.inference_mode()
def capture_pretrained_reference_sites(
    *,
    seed: int = 0,
    seq_len: int = 4,
) -> dict[str, Any]:
    """Capture activations, routing, and logits from a tiny source-faithful model.

    Uses the independently tested runtime kernels (not a second copy of the same
    forward). Sites mirror the self-consistency dump plan in
    ``docs/MINIMAL_PYTORCH_RUNTIME.md`` §4.2 without claiming IFM parity.
    """
    model = build_tiny_huginn(seed=seed)
    tokens = torch.arange(seq_len, dtype=torch.long).unsqueeze(0) % model.cfg.vocab_size
    out = model(tokens, return_intermediates=True)
    assert isinstance(out, dict)
    routing = out["routing"]
    # Sample recurrent routing keys for documentation.
    recurrent_keys = sorted(
        [k for k in routing if k[0] == "recurrent"],
        key=lambda k: (k[1], k[2]),
    )
    sample_key = recurrent_keys[0] if recurrent_keys else None
    sample_trace = routing[sample_key] if sample_key is not None else None
    logits: Tensor = out["logits"]
    return {
        "sites": {
            "input_embeds_shape": list(out["input_embeds"].shape),
            "hidden_shape": list(out["hidden"].shape),
            "logits_shape": list(logits.shape),
            "logits_finite": bool(torch.isfinite(logits).all().item()),
            "n_routing_traces": len(routing),
            "n_injection_boundaries": len(out["injection_boundaries"]),
            "layer_calls": int(out["layer_calls"]),
            "sample_routing_key": (
                None
                if sample_key is None
                else {
                    "stage": sample_key[0],
                    "iteration": sample_key[1],
                    "layer_id": sample_key[2],
                    "indices_shape": list(sample_trace.indices.shape),
                    "scores_shape": list(sample_trace.scores.shape),
                }
            ),
        },
        "independent_of_ifm_golden_dumps": True,
        "note": (
            "Fixture capture exercises the reference-locked kernels end-to-end; "
            "it is not a substitute for IFM pretrained golden tensors"
        ),
    }


def independent_xllm_reference_path() -> dict[str, Any]:
    """Describe and execute the local independent reference gate (CPU-safe)."""
    available, status = try_import_xllm()
    report = differential_report()
    formula = report["formula_level_checks"]
    formula_ok = all(bool(v.get("ok")) for v in formula.values() if isinstance(v, dict))
    upstream = report["upstream_xllm_differential"]
    routing = _routing_vs_reference()
    sites = capture_pretrained_reference_sites()
    sites_ok = (
        bool(sites["sites"]["logits_finite"])
        and sites["sites"]["n_routing_traces"] == sites["sites"]["layer_calls"]
    )
    ok = formula_ok and routing["ok"] and sites_ok
    return {
        "task_id": "T005-S2-B-REF",
        "xllm_commit": XLLM_COMMIT,
        "independent_of_runtime_self_consistency": True,
        "forbidden_as_independent_validation": [
            "run_twice_same_runtime",
            "hooked_equals_unhooked_alone",
            "published_benchmark_score_alone",
        ],
        "reference_module": REFERENCE_MODULE,
        "differential_module": DIFFERENTIAL_MODULE,
        "paths": {
            "formula_level": {
                "description": (
                    "Compare runtime kernels against independently re-derived "
                    "formulas in references.py (must not import runtime kernels)"
                ),
                "status": "executed_local",
                "ok": formula_ok,
                "checks": formula,
            },
            "routing_activations_logits": {
                "description": (
                    "Source-derived routing vs reference + end-to-end capture of "
                    "activations, routing traces, and logits on a tiny fixture"
                ),
                "status": "executed_local",
                "ok": routing["ok"] and sites_ok,
                "routing_vs_reference": routing,
                "site_capture": sites,
            },
            "upstream_xllm_modules": {
                "description": (
                    "Execute stock xLLM modules when importable, with explicit "
                    "substitutions for GroupRMSNorm/mgmm/FA3"
                ),
                "xllm_importable": available,
                "xllm_status": status,
                "executed": bool(upstream.get("executed")),
                "attempt": upstream.get("attempt"),
                "status": (
                    "executed"
                    if upstream.get("executed")
                    else "inaccessible_without_xllm_extension"
                ),
            },
        },
        "inaccessible_upstream_components": list(INACCESSIBLE_UPSTREAM),
        "unsupported_without_extension": list(UNSUPPORTED_WITHOUT_XLLM_EXTENSION),
        "fidelity_limitations": list(FIDELITY_LIMITATIONS),
        "claim": (
            "Formula-level agreement plus fixture site capture is necessary but "
            "not sufficient for pretrained fidelity; IFM golden dumps remain "
            "inaccessible; self-consistency is excluded as independent evidence."
        ),
        "ok": ok,
    }
