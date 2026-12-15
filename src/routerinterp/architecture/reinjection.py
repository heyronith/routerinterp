"""F8 recurrent input-reinjection characterization (T006).

Linear retention diagnostic ‖Dδ‖/‖δ‖ is **not** a prediction of the complete
nonlinear trajectory after reinjection through subsequent layers.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.injection import DiagonalInputInjection
from routerinterp.runtime.references import ref_diagonal_injection


def injection_operator_tensors(
    inj: DiagonalInputInjection,
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """Learned injection parameters and diagonal retention operator D."""
    a_log = inj.A_log.detach()
    dt_bias = inj.dt_bias.detach()
    weight = inj.input_adapter.weight.detach()
    if dtype is not None:
        a_log = a_log.to(dtype=dtype)
        dt_bias = dt_bias.to(dtype=dtype)
        weight = weight.to(dtype=dtype)
    dt = F.softplus(dt_bias)
    a = torch.exp(a_log)
    d = torch.exp(-dt * a)
    return {
        "A_log": a_log,
        "dt_bias": dt_bias,
        "dt": dt,
        "a": a,
        "D": d,
        "input_adapter_weight": weight,
    }


def tensor_stats(x: Tensor, *, name: str) -> dict[str, Any]:
    xf = x.detach().float().reshape(-1)
    return {
        "name": name,
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "numel": int(xf.numel()),
        "norm_l2": float(torch.linalg.vector_norm(xf).item()),
        "mean": float(xf.mean().item()),
        "std": float(xf.std(unbiased=False).item()),
        "min": float(xf.min().item()),
        "max": float(xf.max().item()),
        "abs_mean": float(xf.abs().mean().item()),
    }


def per_dimension_retention_stats(d: Tensor) -> dict[str, Any]:
    df = d.detach().float().reshape(-1)
    return {
        "n_dims": int(df.numel()),
        "mean": float(df.mean().item()),
        "std": float(df.std(unbiased=False).item()),
        "min": float(df.min().item()),
        "max": float(df.max().item()),
        "median": float(df.median().item()),
        "p05": float(torch.quantile(df, 0.05).item()),
        "p95": float(torch.quantile(df, 0.95).item()),
        "fraction_gt_0_9": float((df > 0.9).float().mean().item()),
        "fraction_lt_0_1": float((df < 0.1).float().mean().item()),
        "note": (
            "Per-dimension diagonal entries of D=exp(-dt·a). Linear retention "
            "only; not a nonlinear trajectory prediction."
        ),
    }


def verify_injection_equation(
    inj: DiagonalInputInjection,
    state: Tensor,
    input_embeds: Tensor,
    *,
    bf16_atol: float = 2e-2,
) -> dict[str, Any]:
    """Numerically verify h' = D⊙h + dt·(W e), accounting for BF16 rounding."""
    ops = injection_operator_tensors(inj, dtype=state.dtype)
    with torch.inference_mode():
        actual = inj(state, input_embeds)
        # Reference in higher precision then cast, and same-dtype ref.
        ref_same = ref_diagonal_injection(
            state,
            input_embeds,
            ops["input_adapter_weight"],
            ops["A_log"],
            ops["dt_bias"],
        )
        # Explicit decomposition
        retained = state * ops["D"]
        injected = ops["dt"] * F.linear(input_embeds, ops["input_adapter_weight"])
        recomposed = retained + injected
        err_vs_module = float((actual.float() - recomposed.float()).abs().max().item())
        err_vs_ref = float((actual.float() - ref_same.float()).abs().max().item())
        # BF16-aware: compare after casting recomposed through bf16 if needed
        if state.dtype == torch.bfloat16:
            recomposed_bf16 = recomposed.to(torch.bfloat16)
            err_bf16_roundtrip = float(
                (actual.float() - recomposed_bf16.float()).abs().max().item()
            )
        else:
            err_bf16_roundtrip = err_vs_module
    ok = err_vs_module <= bf16_atol and err_vs_ref <= bf16_atol
    return {
        "ok": ok,
        "bf16_atol": bf16_atol,
        "max_abs_err_vs_recomposed": err_vs_module,
        "max_abs_err_vs_ref_diagonal_injection": err_vs_ref,
        "max_abs_err_bf16_roundtrip": err_bf16_roundtrip,
        "equation": "h <- exp(-dt*a)*h + dt*(W e)",
        "dtype": str(state.dtype),
    }


def perturbation_retention_diagnostic(
    d: Tensor,
    *,
    n_trials: int = 8,
    seed: int = 0,
    shapes: list[tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Synthetic engineering perturbations: ‖Dδ‖ / ‖δ‖ (linear diagnostic)."""
    if shapes is None:
        shapes = [(1, 32, int(d.numel())), (1, 128, int(d.numel()))]
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    # Linear diagnostic is CPU-only engineering math (D may live on CUDA).
    d_cpu = d.detach().float().reshape(-1).to("cpu")
    trials: list[dict[str, Any]] = []
    ratios: list[float] = []
    for shape in shapes:
        for trial in range(n_trials):
            delta = torch.randn(shape, generator=g, dtype=torch.float32)
            # Broadcast D over batch/seq
            d_b = d_cpu.reshape(1, 1, -1)
            retained = delta * d_b
            num = float(torch.linalg.vector_norm(retained).item())
            den = float(torch.linalg.vector_norm(delta).item())
            ratio = num / den if den > 0 else float("nan")
            ratios.append(ratio)
            trials.append(
                {
                    "shape": list(shape),
                    "trial": trial,
                    "ratio_Ddelta_over_delta": ratio,
                    "norm_delta": den,
                    "norm_Ddelta": num,
                }
            )
    arr = torch.tensor(ratios, dtype=torch.float32)
    return {
        "trials": trials,
        "n_trials_total": len(trials),
        "ratio_mean": float(arr.mean().item()) if ratios else None,
        "ratio_std": float(arr.std(unbiased=False).item()) if ratios else None,
        "ratio_min": float(arr.min().item()) if ratios else None,
        "ratio_max": float(arr.max().item()) if ratios else None,
        "interpretation_boundary": (
            "Linear retention diagnostic only; do not interpret as a prediction "
            "of the complete nonlinear trajectory after reinjection."
        ),
    }


@torch.inference_mode()
def characterize_reinjection(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    seq_lens: tuple[int, ...] = (32, 128, 256),
    bf16_atol: float = 2e-2,
    perturbation_seed: int = 0,
) -> dict[str, Any]:
    """Full F8 characterization on a loaded model (tiny or pretrained)."""
    inj = model.input_injection
    ops = injection_operator_tensors(inj)
    d_stats = per_dimension_retention_stats(ops["D"])
    param_report = {
        "A_log": tensor_stats(ops["A_log"], name="A_log"),
        "dt_bias": tensor_stats(ops["dt_bias"], name="dt_bias"),
        "dt": tensor_stats(ops["dt"], name="dt"),
        "a": tensor_stats(ops["a"], name="a"),
        "D": tensor_stats(ops["D"], name="D"),
        "input_adapter_weight": tensor_stats(
            ops["input_adapter_weight"], name="input_adapter_weight"
        ),
    }
    pert = perturbation_retention_diagnostic(
        ops["D"],
        seed=perturbation_seed,
        shapes=[(1, s, int(ops["D"].numel())) for s in seq_lens],
    )

    per_seq: list[dict[str, Any]] = []
    for L in seq_lens:
        if tokens.shape[1] != L:
            # Truncate or error — caller should pass matching tokens per length.
            continue
        out = model(tokens, return_intermediates=True)
        assert isinstance(out, dict)
        boundaries = out["injection_boundaries"]
        iter_rows: list[dict[str, Any]] = []
        for b in boundaries:
            before = b.before_injection
            after = b.after_injection
            # Recompute contributions at this boundary
            local = injection_operator_tensors(inj, dtype=before.dtype)
            retained = before * local["D"]
            injected = local["dt"] * F.linear(
                out["input_embeds"], local["input_adapter_weight"]
            )
            retained_norm = float(torch.linalg.vector_norm(retained.float()).item())
            injected_norm = float(torch.linalg.vector_norm(injected.float()).item())
            ratio = (
                retained_norm / injected_norm if injected_norm > 0 else float("nan")
            )
            eq = verify_injection_equation(
                inj, before, out["input_embeds"], bf16_atol=bf16_atol
            )
            iter_rows.append(
                {
                    "iteration": int(b.iteration),
                    "carried_before": tensor_stats(before, name="before_injection"),
                    "retained_contribution": tensor_stats(
                        retained, name="retained_state_contribution"
                    ),
                    "injected_contribution": tensor_stats(
                        injected, name="injected_input_contribution"
                    ),
                    "state_after_injection": tensor_stats(
                        after, name="after_injection"
                    ),
                    "retained_to_injected_norm_ratio": ratio,
                    "injection_equation_check": eq,
                }
            )
        per_seq.append(
            {
                "seq_len": L,
                "n_injection_boundaries": len(iter_rows),
                "iterations": iter_rows,
                "aggregate_retained_to_injected_ratios": [
                    r["retained_to_injected_norm_ratio"] for r in iter_rows
                ],
            }
        )

    return {
        "learned_injection_parameters": param_report,
        "diagonal_retention_operator_D": d_stats,
        "perturbation_retention_diagnostic": pert,
        "per_sequence": per_seq,
        "linear_diagnostic_is_not_nonlinear_trajectory_prediction": True,
        "ok": all(
            all(it["injection_equation_check"]["ok"] for it in s["iterations"])
            for s in per_seq
            if s["iterations"]
        )
        if per_seq
        else True,
    }


@torch.inference_mode()
def characterize_reinjection_multi_length(
    model: HuginnMinimal,
    tokens_by_length: dict[int, Tensor],
    *,
    bf16_atol: float = 2e-2,
    perturbation_seed: int = 0,
) -> dict[str, Any]:
    """Run F8 characterization across representative sequence lengths."""
    inj = model.input_injection
    ops = injection_operator_tensors(inj)
    base = {
        "learned_injection_parameters": {
            "A_log": tensor_stats(ops["A_log"], name="A_log"),
            "dt_bias": tensor_stats(ops["dt_bias"], name="dt_bias"),
            "dt": tensor_stats(ops["dt"], name="dt"),
            "a": tensor_stats(ops["a"], name="a"),
            "D": tensor_stats(ops["D"], name="D"),
            "input_adapter_weight": tensor_stats(
                ops["input_adapter_weight"], name="input_adapter_weight"
            ),
        },
        "diagonal_retention_operator_D": per_dimension_retention_stats(ops["D"]),
        "perturbation_retention_diagnostic": perturbation_retention_diagnostic(
            ops["D"],
            seed=perturbation_seed,
            shapes=[(1, L, int(ops["D"].numel())) for L in sorted(tokens_by_length)],
        ),
        "linear_diagnostic_is_not_nonlinear_trajectory_prediction": True,
    }
    per_seq: list[dict[str, Any]] = []
    all_ok = True
    for L in sorted(tokens_by_length):
        tokens = tokens_by_length[L]
        out = model(tokens, return_intermediates=True)
        assert isinstance(out, dict)
        iter_rows: list[dict[str, Any]] = []
        for b in out["injection_boundaries"]:
            before = b.before_injection
            after = b.after_injection
            local = injection_operator_tensors(inj, dtype=before.dtype)
            retained = before * local["D"]
            injected = local["dt"] * F.linear(
                out["input_embeds"], local["input_adapter_weight"]
            )
            retained_norm = float(torch.linalg.vector_norm(retained.float()).item())
            injected_norm = float(torch.linalg.vector_norm(injected.float()).item())
            ratio = (
                retained_norm / injected_norm if injected_norm > 0 else float("nan")
            )
            eq = verify_injection_equation(
                inj, before, out["input_embeds"], bf16_atol=bf16_atol
            )
            all_ok = all_ok and bool(eq["ok"])
            iter_rows.append(
                {
                    "iteration": int(b.iteration),
                    "carried_before": tensor_stats(before, name="before_injection"),
                    "retained_contribution": tensor_stats(
                        retained, name="retained_state_contribution"
                    ),
                    "injected_contribution": tensor_stats(
                        injected, name="injected_input_contribution"
                    ),
                    "state_after_injection": tensor_stats(
                        after, name="after_injection"
                    ),
                    "retained_to_injected_norm_ratio": ratio,
                    "injection_equation_check": eq,
                }
            )
        per_seq.append(
            {
                "seq_len": L,
                "n_injection_boundaries": len(iter_rows),
                "iterations": iter_rows,
            }
        )
    return {
        **base,
        "per_sequence": per_seq,
        "ok": all_ok,
    }
