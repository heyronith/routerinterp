"""BF16 realized perturbation measurement (P2-F2).

Realized δ := modified BF16 state − original BF16 state.
Controls are matched on actual realized perturbation norms.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r2.spec import (
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _as_float64(x: Any) -> np.ndarray:
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy().astype(np.float64).reshape(-1)
    return np.asarray(x, dtype=np.float64).reshape(-1)


def realized_bf16_perturbation(
    original_state: Any,
    requested_delta: Any,
) -> dict[str, Any]:
    """Measure realized perturbation via BF16 state difference.

    Procedure:
    1. Cast original state to BF16.
    2. Form modified state = BF16(float(original_bf16) + requested_delta).
    3. realized = float(modified_bf16) - float(original_bf16).
    """
    if torch is None:
        # NumPy fallback approximating BF16 via truncation of float32 mantissa
        orig = _as_float64(original_state)
        req = _as_float64(requested_delta)
        # Approximate BF16: round to nearest even at 8-bit mantissa via float16 stand-in
        # Prefer torch path in production; this path is for CPU CI without CUDA.
        orig_bf = orig.astype(np.float32)
        # Use float16 as lower-precision stand-in only when torch absent
        orig_q = orig_bf.astype(np.float16).astype(np.float32)
        modified_q = (
            (orig_q + req.astype(np.float32)).astype(np.float16).astype(np.float32)
        )
        realized = (modified_q - orig_q).astype(np.float64)
        backend = "numpy_float16_standin"
    else:
        orig_t = (
            original_state
            if isinstance(original_state, torch.Tensor)
            else torch.as_tensor(original_state, dtype=torch.float32)
        )
        req_t = (
            requested_delta
            if isinstance(requested_delta, torch.Tensor)
            else torch.as_tensor(requested_delta, dtype=torch.float32)
        )
        orig_bf16 = orig_t.to(dtype=torch.bfloat16)
        # The intervention adds the perturbation after casting it to the
        # carried-state dtype. Match that arithmetic when planning controls.
        requested_bf16 = req_t.to(dtype=torch.bfloat16)
        modified_bf16 = (orig_bf16 + requested_bf16).to(dtype=torch.bfloat16)
        realized_t = modified_bf16.float() - orig_bf16.float()
        realized = realized_t.detach().cpu().numpy().astype(np.float64).reshape(-1)
        req = req_t.detach().float().cpu().numpy().astype(np.float64).reshape(-1)
        backend = "torch_bfloat16"

    req = _as_float64(requested_delta) if torch is None else req
    req_n = float(np.linalg.norm(req))
    real_n = float(np.linalg.norm(realized))
    ratio = real_n / req_n if req_n > 0 else 0.0
    cos = (
        float(np.dot(req, realized) / (req_n * real_n))
        if req_n > 0 and real_n > 0
        else 0.0
    )
    accepted = ratio >= REALIZED_NORM_RATIO_MIN and cos >= REALIZED_COSINE_MIN
    return {
        "ok": True,
        "backend": backend,
        "definition": "modified_bf16_state_minus_original_bf16_state",
        "requested_norm": req_n,
        "realized_norm": real_n,
        "realized_over_requested": ratio,
        "directional_cosine": cos,
        "accepted_dose": accepted,
        "thresholds": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "realized_vector": realized.tolist(),
    }


def match_controls_on_realized_norm(
    treatment_realized_norm: float,
    control_directions: list[np.ndarray],
    *,
    original_state: Any,
    atol_frac: float = 0.05,
) -> dict[str, Any]:
    """Scale control directions so realized norms match treatment (P2-F1/F2)."""
    matched = []
    for i, direction in enumerate(control_directions):
        d = np.asarray(direction, dtype=np.float64).reshape(-1)
        dn = float(np.linalg.norm(d))
        if dn == 0:
            matched.append({"ok": False, "index": i, "reason": "zero_direction"})
            continue
        # binary search scale so realized_norm ≈ treatment
        lo, hi = 0.0, max(treatment_realized_norm * 4.0, 1.0)
        best = None
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            meas = realized_bf16_perturbation(original_state, d / dn * mid)
            rn = float(meas["realized_norm"])
            best = {**meas, "scale": mid, "index": i}
            if rn < treatment_realized_norm:
                lo = mid
            else:
                hi = mid
        assert best is not None
        rel = abs(best["realized_norm"] - treatment_realized_norm) / max(
            treatment_realized_norm, 1e-12
        )
        best["matched"] = rel <= atol_frac
        best["rel_norm_error"] = rel
        matched.append(best)
    return {
        "ok": True,
        "treatment_realized_norm": treatment_realized_norm,
        "atol_frac": atol_frac,
        "controls": matched,
        "n_matched": sum(1 for m in matched if m.get("matched")),
    }
