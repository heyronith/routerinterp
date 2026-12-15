"""Complete differential execution harness (ITR-01-R1-A).

Compares computational paths across all 112 Huginn routing sites with:
finite-value checks, unordered top-2 disagreement, gate-mass TVD, decision
margins, activation / logit diffs, output KL, and site-specific 2× floor gates.
Benign-floor batch comparisons hold recurrent init constant via
``identical_batch_init=True``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.differential_study import (
    gate_mass_tvd,
    unordered_top2_disagreement,
)
from routerinterp.fidelity.floor_acceptance import (
    aggregate_site_floor_results,
    site_floor_acceptance,
)
from routerinterp.models.schedule import (
    HUGINN_500B_LOGICAL_LAYER_APPLICATIONS,
    build_huginn_execution_schedule,
)
from routerinterp.runtime.config import HuginnRuntimeConfig

EXPECTED_ROUTING_SITES = HUGINN_500B_LOGICAL_LAYER_APPLICATIONS  # 112


def enumerate_routing_sites(
    cfg: HuginnRuntimeConfig | None = None,
) -> list[tuple[str, int, int]]:
    """Return all (stage, iteration, physical_layer) routing keys in schedule order."""
    if cfg is None:
        prelude, recurrent, coda, loop_times = 8, 12, 8, 8
    else:
        prelude = cfg.huginn_prelude_layers
        recurrent = cfg.huginn_recurrent_layers
        coda = cfg.huginn_coda_layers
        loop_times = cfg.loop_times
    sites: list[tuple[str, int, int]] = []
    for lid in range(prelude):
        sites.append(("prelude", 0, lid))
    for it in range(loop_times):
        for lid in range(prelude, prelude + recurrent):
            sites.append(("recurrent", it, lid))
    for lid in range(prelude + recurrent, prelude + recurrent + coda):
        sites.append(("coda", 0, lid))
    expected = prelude + recurrent * loop_times + coda
    if len(sites) != expected:
        raise RuntimeError(f"site enumeration {len(sites)} != expected {expected}")
    # Cross-check against schedule helper when using the default Huginn-500B shape.
    if cfg is None and len(sites) != len(build_huginn_execution_schedule()):
        raise RuntimeError(
            "site enumeration drifted from build_huginn_execution_schedule"
        )
    return sites


def assert_routing_site_count(
    routing: dict[Any, Any],
    *,
    expected: int = EXPECTED_ROUTING_SITES,
) -> None:
    if len(routing) != expected:
        raise RuntimeError(
            f"expected {expected} routing sites, got {len(routing)}"
        )


def assert_complete_routing_key_coverage(
    routing: dict[Any, Any],
    *,
    expected_keys: list[tuple[str, int, int]] | None = None,
    cfg: HuginnRuntimeConfig | None = None,
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Require exact set equality of routing keys vs the schedule enumeration."""
    if expected_keys is not None:
        expected = list(expected_keys)
    elif cfg is not None:
        expected = enumerate_routing_sites(cfg)
    elif expected_count == EXPECTED_ROUTING_SITES or (
        expected_count is None and len(routing) == EXPECTED_ROUTING_SITES
    ):
        expected = enumerate_routing_sites(None)
    else:
        # Fixture / non-pretrained: require only that keys form a complete set
        # of size ``expected_count`` (caller also cross-checks peer paths).
        if expected_count is not None and len(routing) != expected_count:
            raise RuntimeError(
                f"routing key count {len(routing)} != expected_count {expected_count}"
            )
        expected = sorted(routing.keys(), key=lambda k: (k[0], k[1], k[2]))
    exp_set = set(expected)
    got_set = set(routing.keys())
    missing = sorted(exp_set - got_set)
    extra = sorted(got_set - exp_set)
    ok = not missing and not extra and len(got_set) == len(expected)
    if not ok:
        raise RuntimeError(
            "incomplete routing-key coverage: "
            f"missing={missing[:5]}… extra={extra[:5]}… "
            f"n_expected={len(expected)} n_got={len(got_set)}"
        )
    return {
        "ok": True,
        "n_expected": len(expected),
        "n_got": len(got_set),
        "complete": True,
    }


def finite_value_check(*tensors: Tensor | None) -> dict[str, Any]:
    """Fail if any provided tensor contains NaN or Inf."""
    details: list[dict[str, Any]] = []
    ok = True
    for i, t in enumerate(tensors):
        if t is None:
            continue
        t_f = t.detach().float()
        n_nan = int(torch.isnan(t_f).sum().item())
        n_inf = int(torch.isinf(t_f).sum().item())
        site_ok = n_nan == 0 and n_inf == 0
        ok = ok and site_ok
        details.append(
            {
                "index": i,
                "shape": list(t.shape),
                "n_nan": n_nan,
                "n_inf": n_inf,
                "ok": site_ok,
            }
        )
    return {"ok": ok, "tensors": details}


def gate_mass_distribution(
    scores: Tensor,
    indices: Tensor,
    *,
    n_experts: int,
) -> Tensor:
    """Average gate mass over batch×seq → length-n_experts probability vector."""
    # scores: B L K, indices: B L K
    flat_scores = scores.detach().float().reshape(-1, scores.shape[-1])
    flat_idx = indices.detach().long().reshape(-1, indices.shape[-1])
    mass = torch.zeros(n_experts, dtype=torch.float32, device=scores.device)
    for k in range(flat_scores.shape[-1]):
        mass.scatter_add_(0, flat_idx[:, k], flat_scores[:, k])
    mass = mass / max(1, flat_scores.shape[0])
    return mass


def router_decision_margins(router_logits: Tensor, indices: Tensor) -> dict[str, float]:
    """Margin between selected top-2 min score and the best non-selected expert."""
    logits = router_logits.detach().float()
    # B L N
    probs = torch.sigmoid(logits)
    bsz, slen, n_exp = probs.shape
    flat = probs.reshape(-1, n_exp)
    idx = indices.detach().long().reshape(-1, indices.shape[-1])
    # mask selected
    mask = torch.ones_like(flat, dtype=torch.bool)
    for k in range(idx.shape[-1]):
        mask.scatter_(1, idx[:, k : k + 1], False)
    selected_min = torch.gather(flat, 1, idx).min(dim=-1).values
    # best non-selected
    neg_inf = torch.finfo(flat.dtype).min
    others = flat.masked_fill(~mask, neg_inf)
    best_other = others.max(dim=-1).values
    margins = selected_min - best_other
    return {
        "mean": float(margins.mean().item()),
        "min": float(margins.min().item()),
        "p10": float(torch.quantile(margins, 0.10).item()),
        "p50": float(torch.quantile(margins, 0.50).item()),
        "n": int(margins.numel()),
    }


def output_distribution_kl(logits_a: Tensor, logits_b: Tensor) -> float:
    """Mean token-level KL(softmax(a) || softmax(b)) in nats."""
    a = logits_a.detach().float()
    b = logits_b.detach().float()
    log_pa = torch.log_softmax(a, dim=-1)
    log_pb = torch.log_softmax(b, dim=-1)
    pa = log_pa.exp()
    kl = (pa * (log_pa - log_pb)).sum(dim=-1)
    return float(kl.mean().item())


def max_abs_diff(a: Tensor, b: Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max().item())


def _indices_list(indices: Tensor) -> list[int]:
    # Use first batch row, flattened unique top-2 per position aggregated? For
    # site-level disagreement rate we compare unordered sets per token.
    return [int(x) for x in indices.detach().cpu().reshape(-1).tolist()]


def site_identity_disagreement_rate(
    indices_a: Tensor,
    indices_b: Tensor,
) -> dict[str, Any]:
    """Per-token unordered top-2 disagreement rate (row 0 if batched)."""
    a = indices_a.detach()
    b = indices_b.detach()
    if a.shape[0] > 1:
        a = a[:1]
    if b.shape[0] > 1:
        b = b[:1]
    if a.shape != b.shape:
        raise ValueError(f"index shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
    # a, b: 1 L K
    n = a.shape[1]
    n_dis = 0
    for t in range(n):
        if unordered_top2_disagreement(
            [int(x) for x in a[0, t].tolist()],
            [int(x) for x in b[0, t].tolist()],
        ):
            n_dis += 1
    rate = n_dis / max(1, n)
    return {"n_tokens": n, "n_disagree": n_dis, "rate": rate}


def compare_routing_site(
    key: tuple[str, int, int],
    trace_a: Any,
    trace_b: Any,
    *,
    n_experts: int,
) -> dict[str, Any]:
    """Compare one routing site between two forwards."""

    def _get(trace: Any, name: str) -> Tensor:
        if isinstance(trace, dict):
            return trace[name]
        return getattr(trace, name)

    idx_a = _get(trace_a, "indices")
    idx_b = _get(trace_b, "indices")
    scores_a = _get(trace_a, "scores")
    scores_b = _get(trace_b, "scores")
    logits_a = _get(trace_a, "router_logits")
    logits_b = _get(trace_b, "router_logits")

    finite = finite_value_check(idx_a, idx_b, scores_a, scores_b, logits_a, logits_b)
    disag = site_identity_disagreement_rate(idx_a, idx_b)
    mass_a = gate_mass_distribution(scores_a, idx_a, n_experts=n_experts)
    mass_b = gate_mass_distribution(scores_b, idx_b, n_experts=n_experts)
    tvd = gate_mass_tvd(mass_a.tolist(), mass_b.tolist())
    margins_a = router_decision_margins(logits_a, idx_a)
    margins_b = router_decision_margins(logits_b, idx_b)
    return {
        "site": {"stage": key[0], "iteration": key[1], "physical_layer": key[2]},
        "finite": finite,
        "unordered_top2_disagreement": disag,
        "gate_mass_tvd": tvd,
        "router_logit_max_abs": max_abs_diff(logits_a, logits_b),
        "decision_margins_a": margins_a,
        "decision_margins_b": margins_b,
        "ok": bool(finite["ok"]),
    }


def compare_per_layer_activations(
    post_a: dict[Any, Tensor],
    post_b: dict[Any, Tensor],
    *,
    expected_sites: int,
) -> dict[str, Any]:
    """Per-logical-layer activation max-abs diffs (not final-hidden alone)."""
    if len(post_a) != expected_sites or len(post_b) != expected_sites:
        raise RuntimeError(
            f"post-block activation coverage {len(post_a)}/{len(post_b)} "
            f"!= expected {expected_sites}"
        )
    per_site: dict[str, Any] = {}
    finite_ok = True
    max_abs_global = 0.0
    for key in sorted(post_a.keys(), key=lambda k: (k[0], k[1], k[2])):
        if key not in post_b:
            raise KeyError(f"missing post-block activation in b: {key}")
        a = post_a[key]
        b = post_b[key]
        fin = finite_value_check(a, b)
        finite_ok = finite_ok and bool(fin["ok"])
        err = max_abs_diff(a, b)
        max_abs_global = max(max_abs_global, err)
        label = f"{key[0]}|{key[1]}|{key[2]}"
        per_site[label] = {
            "max_abs": err,
            "finite": fin,
            "ok": bool(fin["ok"]),
        }
    return {
        "n_sites": len(per_site),
        "expected_sites": expected_sites,
        "per_site": per_site,
        "max_abs_over_sites": max_abs_global,
        "all_finite": finite_ok,
        "ok": len(per_site) == expected_sites and finite_ok,
    }


def compare_path_outputs(
    out_a: dict[str, Any],
    out_b: dict[str, Any],
    *,
    n_experts: int,
    expected_sites: int = EXPECTED_ROUTING_SITES,
    expected_keys: list[tuple[str, int, int]] | None = None,
) -> dict[str, Any]:
    """Full path-vs-path comparison over all routing sites + outputs."""
    routing_a = out_a["routing"]
    routing_b = out_b["routing"]
    assert_routing_site_count(routing_a, expected=expected_sites)
    assert_routing_site_count(routing_b, expected=expected_sites)
    if set(routing_a.keys()) != set(routing_b.keys()):
        raise RuntimeError("routing key sets differ between compared paths")
    cov_a = assert_complete_routing_key_coverage(
        routing_a,
        expected_keys=expected_keys,
        expected_count=expected_sites,
    )
    cov_b = assert_complete_routing_key_coverage(
        routing_b,
        expected_keys=expected_keys,
        expected_count=expected_sites,
    )

    site_reports: dict[str, Any] = {}
    for key in sorted(routing_a.keys(), key=lambda k: (k[0], k[1], k[2])):
        if key not in routing_b:
            raise KeyError(f"missing site in b: {key}")
        label = f"{key[0]}|{key[1]}|{key[2]}"
        site_reports[label] = compare_routing_site(
            key, routing_a[key], routing_b[key], n_experts=n_experts
        )

    logits_a = out_a["logits"]
    logits_b = out_b["logits"]
    hidden_a = out_a.get("hidden")
    hidden_b = out_b.get("hidden")
    finite_out = finite_value_check(logits_a, logits_b, hidden_a, hidden_b)

    post_a = out_a.get("post_block") or {}
    post_b = out_b.get("post_block") or {}
    per_layer: dict[str, Any] | None = None
    if post_a and post_b:
        per_layer = compare_per_layer_activations(
            post_a, post_b, expected_sites=expected_sites
        )

    return {
        "n_sites": len(site_reports),
        "expected_sites": expected_sites,
        "routing_key_coverage": {"a": cov_a, "b": cov_b},
        "sites": site_reports,
        "activation_max_abs_final_hidden": (
            max_abs_diff(hidden_a, hidden_b)
            if hidden_a is not None and hidden_b is not None
            else None
        ),
        # Back-compat alias used by earlier R1-A tests/reports.
        "activation_max_abs": (
            max_abs_diff(hidden_a, hidden_b)
            if hidden_a is not None and hidden_b is not None
            else None
        ),
        "per_layer_activations": per_layer,
        "final_logit_max_abs": max_abs_diff(logits_a, logits_b),
        "output_distribution_kl": output_distribution_kl(logits_a, logits_b),
        "finite_outputs": finite_out,
        "all_finite": bool(finite_out["ok"])
        and all(s["ok"] for s in site_reports.values())
        and (per_layer is None or bool(per_layer["all_finite"])),
        "ok": len(site_reports) == expected_sites
        and bool(finite_out["ok"])
        and all(s["ok"] for s in site_reports.values())
        and (per_layer is None or bool(per_layer["ok"])),
    }


def benign_floor_from_batch_pair(
    out_b1: dict[str, Any],
    out_b2: dict[str, Any],
    *,
    n_experts: int,
    expected_sites: int = EXPECTED_ROUTING_SITES,
    expected_keys: list[tuple[str, int, int]] | None = None,
    require_identical_batch_init: bool = True,
) -> dict[str, Any]:
    """Benign floor: same path at B=1 vs row-0 of B=2 (identical_batch_init)."""
    if require_identical_batch_init:
        if out_b1.get("identical_batch_init") is not True:
            raise RuntimeError(
                "benign floor requires out_b1 identical_batch_init=True"
            )
        if out_b2.get("identical_batch_init") is not True:
            raise RuntimeError(
                "benign floor requires out_b2 identical_batch_init=True"
            )
    routing_b1 = out_b1["routing"]
    routing_b2 = out_b2["routing"]
    assert_routing_site_count(routing_b1, expected=expected_sites)
    assert_routing_site_count(routing_b2, expected=expected_sites)
    if set(routing_b1.keys()) != set(routing_b2.keys()):
        raise RuntimeError("floor B1/B2 routing key sets differ")
    assert_complete_routing_key_coverage(
        routing_b1, expected_keys=expected_keys, expected_count=expected_sites
    )
    assert_complete_routing_key_coverage(
        routing_b2, expected_keys=expected_keys, expected_count=expected_sites
    )

    # Finite checks on all routing tensors at every site.
    finite_sites_ok = True
    floors: dict[str, Any] = {}
    for key in sorted(routing_b1.keys(), key=lambda k: (k[0], k[1], k[2])):
        label = f"{key[0]}|{key[1]}|{key[2]}"

        def _get(trace: Any, name: str) -> Tensor:
            return trace[name] if isinstance(trace, dict) else getattr(trace, name)

        t1 = routing_b1[key]
        t2 = routing_b2[key]
        fin = finite_value_check(
            _get(t1, "indices"),
            _get(t2, "indices"),
            _get(t1, "scores"),
            _get(t2, "scores"),
            _get(t1, "router_logits"),
            _get(t2, "router_logits"),
        )
        finite_sites_ok = finite_sites_ok and bool(fin["ok"])

        def _idx(trace: Any) -> Tensor:
            t = trace["indices"] if isinstance(trace, dict) else trace.indices
            return t[:1]  # row 0

        disag = site_identity_disagreement_rate(
            _idx(routing_b1[key]), _idx(routing_b2[key])
        )
        floors[label] = {
            "site": {"stage": key[0], "iteration": key[1], "physical_layer": key[2]},
            "benign_floor_rate": disag["rate"],
            "n_tokens": disag["n_tokens"],
            "n_experts": n_experts,
            "finite": fin,
        }
    return {
        "protocol": "identical_inputs_identical_batch_init_B1_vs_B2_row0",
        "identical_batch_init_required": True,
        "identical_batch_init_enforced": require_identical_batch_init,
        "n_sites": len(floors),
        "expected_sites": expected_sites,
        "routing_key_coverage_complete": len(floors) == expected_sites,
        "all_finite": finite_sites_ok,
        "floors": floors,
        "ok": len(floors) == expected_sites and finite_sites_ok,
    }


def apply_floor_acceptance_to_comparison(
    comparison: dict[str, Any],
    floor_report: dict[str, Any],
) -> dict[str, Any]:
    """Combine path-vs-D disagreement with benign floors → site acceptance."""
    if floor_report.get("identical_batch_init_enforced") and not floor_report.get(
        "ok"
    ):
        raise RuntimeError(
            "floor report failed coverage/finite/identical_batch_init gates"
        )
    site_results: dict[str, dict[str, Any]] = {}
    floors = floor_report["floors"]
    # Complete routing-key coverage: every comparison site must have a floor.
    missing_floor = sorted(set(comparison["sites"]) - set(floors))
    extra_floor = sorted(set(floors) - set(comparison["sites"]))
    if missing_floor or extra_floor:
        raise RuntimeError(
            "floor/comparison site key mismatch: "
            f"missing_floor={missing_floor[:5]} extra_floor={extra_floor[:5]}"
        )
    for label, site in comparison["sites"].items():
        floor_entry = floors[label]
        floor_rate = float(floor_entry["benign_floor_rate"])
        n_tok = int(site["unordered_top2_disagreement"]["n_tokens"])
        floor_n = int(floor_entry["n_tokens"])
        rate = float(site["unordered_top2_disagreement"]["rate"])
        site_results[label] = site_floor_acceptance(
            disagreement_rate=rate,
            benign_floor_rate=floor_rate,
            n_tokens=n_tok,
            floor_n_tokens=floor_n,
        )
    agg = aggregate_site_floor_results(
        site_results, expected_n_sites=int(comparison["expected_sites"])
    )
    return {
        "site_results": site_results,
        "aggregate": agg,
        "matched_token_denominators_enforced": True,
        "ok": bool(agg["ok"]),
    }


def per_choice_nll_difference(nll_a: list[float], nll_b: list[float]) -> dict[str, Any]:
    if len(nll_a) != len(nll_b):
        raise ValueError("NLL length mismatch")
    diffs = [float(x) - float(y) for x, y in zip(nll_a, nll_b, strict=True)]
    return {
        "diffs": diffs,
        "max_abs": max(abs(d) for d in diffs) if diffs else 0.0,
        "mean": sum(diffs) / len(diffs) if diffs else 0.0,
        "n": len(diffs),
    }


def harness_metric_manifest() -> dict[str, Any]:
    return {
        "expected_routing_sites": EXPECTED_ROUTING_SITES,
        "metrics": (
            "unordered_top2_expert_identity_disagreement",
            "gate_mass_tvd_25_experts",
            "router_logit_differences",
            "router_decision_margins",
            "per_layer_activation_differences",
            "activation_and_final_logit_differences",
            "output_distribution_kl",
            "per_choice_nll_differences",
            "finite_value_checks",
            "complete_routing_key_coverage",
        ),
        "floor": {
            "rule": "disagreement <= 2 * benign_floor (exact 0 if floor == 0)",
            "identical_batch_init": True,
            "matched_token_denominators": True,
            "finite_value_checks": True,
            "complete_routing_key_coverage": True,
        },
        "math_constants_ok": math.isfinite(EXPECTED_ROUTING_SITES),
    }
