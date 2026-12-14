"""Primary-vs-independent numerical comparison helpers (T005-S2-F).

The independent forward itself lives in ``independent_forward.py`` and must not
import primary runtime kernels. This module is the only place that loads
``HuginnMinimal`` for differential checks.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.independent_forward import (
    _FORBIDDEN_RUNTIME_MODULES,
    _max_abs,
    apply_locked_numerical_thresholds,
    assert_independent_import_graph,
    independent_forward,
    weight_pack_from_state_dict,
)
from routerinterp.runtime.huginn import HuginnMinimal


@torch.inference_mode()
def compare_to_primary(
    tokens: Tensor,
    primary_module: HuginnMinimal,
) -> dict[str, Any]:
    """Compare independent forward intermediates/logits to primary ``forward``."""
    cfg = primary_module.cfg
    pack = weight_pack_from_state_dict(
        {k: v.detach().clone() for k, v in primary_module.state_dict().items()},
        cfg,
        source="module_state_dict_clone",
    )
    primary = primary_module.forward(tokens, return_intermediates=True)
    assert isinstance(primary, dict)
    indep = independent_forward(tokens, pack, return_intermediates=True)

    logit_err = _max_abs(primary["logits"], indep["logits"])
    hidden_err = _max_abs(primary["hidden"], indep["hidden"])
    embed_err = _max_abs(primary["input_embeds"], indep["input_embeds"])

    routing_reports: list[dict[str, Any]] = []
    idx_ok_all = True
    score_errs: list[float] = []
    for key, p_trace in primary["routing"].items():
        i_trace = indep["routing"][key]
        idx_ok = bool(torch.equal(p_trace.indices, i_trace["indices"]))
        score_err = _max_abs(p_trace.scores, i_trace["scores"])
        score_errs.append(score_err)
        idx_ok_all = idx_ok_all and idx_ok
        routing_reports.append(
            {
                "key": list(key),
                "indices_exact": idx_ok,
                "scores_max_abs_err": score_err,
            }
        )

    inj_errs: list[float] = []
    for p_b, i_b in zip(
        primary["injection_boundaries"], indep["injection_boundaries"], strict=True
    ):
        inj_errs.append(_max_abs(p_b.after_injection, i_b["after_injection"]))

    full_schedule = cfg.num_layers == 28 and cfg.loop_times == 8
    site_checks = apply_locked_numerical_thresholds(
        idx_ok_all=idx_ok_all,
        score_errs=score_errs,
        inj_errs=inj_errs,
        logit_err=logit_err,
        hidden_err=hidden_err,
        embed_err=embed_err,
        layer_calls_primary=int(primary["layer_calls"]),
        layer_calls_independent=int(indep["layer_calls"]),
        full_pretrained_schedule=full_schedule,
    )
    ok = all(bool(v["ok"]) for v in site_checks.values()) and idx_ok_all
    return {
        "ok": ok,
        "independent_of_primary_forward": True,
        "forbidden_runtime_kernels": list(_FORBIDDEN_RUNTIME_MODULES),
        "import_graph": assert_independent_import_graph(),
        "coverage": [
            "attention",
            "rope",
            "normalization",
            "expert_computation",
            "routing",
            "input_injection",
            "recurrent_initialization",
            "output_logits",
        ],
        "errors": {
            "logits_max_abs_err": logit_err,
            "hidden_max_abs_err": hidden_err,
            "input_embeds_max_abs_err": embed_err,
            "injection_max_abs_err": max(inj_errs) if inj_errs else 0.0,
            "routing_scores_max_abs_err": max(score_errs) if score_errs else 0.0,
        },
        "routing_reports_n": len(routing_reports),
        "routing_indices_exact": idx_ok_all,
        "threshold_checks": site_checks,
        "locked_thresholds_task": "T005-S2-B-THRESH",
        "tokens_shape": list(tokens.shape),
        "layer_calls": int(indep["layer_calls"]),
        "claims_pretrained_fidelity": False,
        "note": (
            "Agreement with the primary runtime is necessary for numerical "
            "fidelity; IFM Hub golden dumps remain inaccessible."
        ),
    }


def short_prompt_comparison(
    *,
    seed: int = 0,
    seq_len: int = 4,
) -> dict[str, Any]:
    """Deterministic short-prompt comparison on the tiny fixture."""
    from routerinterp.runtime.fixtures import build_tiny_huginn

    torch.manual_seed(seed)
    model = build_tiny_huginn(seed=seed)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, seq_len))
    report = compare_to_primary(tokens, model)
    pack = weight_pack_from_state_dict(
        {k: v.detach().clone() for k, v in model.state_dict().items()},
        model.cfg,
        source="module_state_dict_clone",
    )
    a = independent_forward(tokens, pack)["logits"]
    b = independent_forward(tokens, pack)["logits"]
    self_ok = bool(torch.equal(a, b))
    report["F8_self_consistency_short_prompt"] = {
        "observed": self_ok,
        "ok": self_ok,
        "independent_validation": False,
    }
    report["ok"] = bool(report["ok"] and self_ok)
    return report
