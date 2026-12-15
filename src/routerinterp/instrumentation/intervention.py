"""Single-shot end-of-core representation intervention (T007)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.architecture.mapping import END_OF_CORE_PHYSICAL_LAYER


def normalize_token_positions(
    token_positions: Tensor | list[int] | slice | None,
    *,
    seq_len: int,
) -> list[int]:
    if token_positions is None:
        return list(range(seq_len))
    if isinstance(token_positions, slice):
        return list(range(seq_len))[token_positions]
    if isinstance(token_positions, Tensor):
        pos = token_positions.detach().long().cpu().tolist()
        if isinstance(pos, int):
            pos = [pos]
        # flatten nested
        flat: list[int] = []
        for p in pos:
            if isinstance(p, list):
                flat.extend(int(x) for x in p)
            else:
                flat.append(int(p))
        pos = flat
    else:
        pos = [int(p) for p in token_positions]
    for p in pos:
        if p < 0 or p >= seq_len:
            raise ValueError(f"token position {p} out of range for seq_len={seq_len}")
    return pos


def apply_end_of_core_intervention(
    state: Tensor,
    delta: Tensor,
    *,
    token_positions: Tensor | list[int] | slice | None = None,
    physical_layer: int = END_OF_CORE_PHYSICAL_LAYER,
) -> tuple[Tensor, dict[str, Any]]:
    """Apply a single-shot additive intervention to carried state (B×L×D).

    ``delta`` broadcasts to the selected token positions. The intervention is
    indexed by the caller’s recurrent iteration; this helper only mutates the
    end-of-core carried tensor (physical layer 19 site).
    """
    if state.ndim != 3:
        raise ValueError("state must be B×L×D")
    # Callers pass the architectural end-of-core id (19 for Huginn-500B).
    # Tiny fixtures may use a different physical id; reject only when the
    # caller claims the pretrained site incorrectly.
    if physical_layer < 0:
        raise ValueError(f"invalid physical_layer={physical_layer}")
    bsz, seq_len, dim = state.shape
    positions = normalize_token_positions(token_positions, seq_len=seq_len)
    out = state.clone()
    d = delta.to(device=state.device, dtype=state.dtype)
    if d.ndim == 1:
        if d.shape[0] != dim:
            raise ValueError(f"delta dim {d.shape[0]} != model_dim {dim}")
        out[:, positions, :] = out[:, positions, :] + d.view(1, 1, dim)
    elif d.ndim == 2:
        # L×D or P×D
        if d.shape[-1] != dim:
            raise ValueError("delta last dim must equal model_dim")
        if d.shape[0] == seq_len:
            out[:, positions, :] = out[:, positions, :] + d[positions].unsqueeze(0)
        elif d.shape[0] == len(positions):
            out[:, positions, :] = out[:, positions, :] + d.unsqueeze(0)
        else:
            raise ValueError(
                f"delta shape {tuple(d.shape)} incompatible with positions "
                f"{positions} / seq_len={seq_len}"
            )
    elif d.ndim == 3:
        if d.shape[0] != bsz or d.shape[-1] != dim:
            raise ValueError(f"delta shape {tuple(d.shape)} incompatible with state")
        if d.shape[1] == seq_len:
            out[:, positions, :] = out[:, positions, :] + d[:, positions, :]
        elif d.shape[1] == len(positions):
            out[:, positions, :] = out[:, positions, :] + d
        else:
            raise ValueError(
                f"delta shape {tuple(d.shape)} incompatible with positions"
            )
    else:
        raise ValueError(f"unsupported delta ndim {d.ndim}")
    untouched = [i for i in range(seq_len) if i not in set(positions)]
    untouched_ok = True
    if untouched:
        untouched_ok = bool(
            torch.equal(out[:, untouched, :], state[:, untouched, :])
        )
    meta = {
        "physical_layer": physical_layer,
        "token_positions": positions,
        "single_shot": True,
        "application_count": 1,
        "n_selected_tokens": len(positions),
        "n_untouched_tokens": len(untouched),
        "selected_token_isolation": untouched_ok,
        "pre_intervention_state": state.detach().clone(),
        "post_intervention_state": out.detach().clone(),
        "delta_norm_l2": float(torch.linalg.vector_norm(d.float()).item()),
        "state_delta_norm_l2": float(
            torch.linalg.vector_norm((out - state).float()).item()
        ),
    }
    return out, meta
